package com.example.vision

import android.os.SystemClock
import com.example.model.AnalogControlMode
import com.example.model.CalibrationSettings
import com.example.model.CustomGestureTemplate
import com.example.model.DetectionSource
import com.example.model.DetectorTelemetry
import com.example.model.DeviceAction
import com.example.model.GestureType
import com.example.model.NormalizedPoint
import com.example.model.NormalizedRect
import com.example.model.PipelineStage
import com.example.model.PointerMode
import com.example.model.SpatioTemporalSample
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

internal data class NormalizedHandFrame(
  val source: DetectionSource,
  val smoothX: Float,
  val smoothY: Float,
  val avgZ: Float = 0f,
  val palmSpan: Float = 0.2f,
  val wristAngleDeg: Float = 0f,
  val wristAngleRad: Float = 0f,
  val fingerCount: Int = 5,
  val pinchRatio: Float = 1f,
  val isPinched: Boolean = false,
  val isOpenPinch: Boolean = true,
  val pinchDistanceCm: Float? = null,
  val hasPinchDistance: Boolean = true,
  val supportsRotaryKnob: Boolean = false,
  val supportsTemporalClassifier: Boolean = false,
  val enforcePalmHoldFingerGate: Boolean = false,
  val staticPose: GestureType? = null,
  val stableStaticGesture: GestureType? = null,
  val airPushDetected: Boolean = false,
  val bimanualGesture: GestureType? = null,
  val pinchConfidence: Float = 0.94f,
  val speed: Float = 0f,
)

internal class HandInteractionProcessor(
  private val actionForGestureProvider: (GestureType) -> DeviceAction,
  private val customTemplatesProvider: () -> List<CustomGestureTemplate>,
  private val onGestureDetected: (RawGestureDetection) -> Unit,
  private val onCustomGestureDetected: (CustomGestureTemplate, Float) -> Unit,
  private val onAnalogLevelChanged: (AnalogControlMode, Float) -> Unit,
  private val onPointerPositionUpdated: (NormalizedPoint?, PointerMode, Boolean, Boolean) -> Unit,
  private val onPointerTap: (NormalizedPoint, PointerMode) -> Unit,
  private val onPointerDragStart: (NormalizedPoint, PointerMode) -> Unit,
  private val onPointerDragMove: (NormalizedPoint, PointerMode) -> Unit,
  private val onPointerDragEnd: (NormalizedPoint, PointerMode) -> Unit,
  private val onRecordingPointsUpdated: (List<NormalizedPoint>, List<SpatioTemporalSample>) -> Unit,
  private val onWakeUnlocked: () -> Unit,
  initialSoftPaused: Boolean = false,
  initialRecording: Boolean = false,
  private val onSoftPauseChanged: (Boolean) -> Unit = {},
  private val onAnalogDisengaged: () -> Unit = {},
) {
  companion object {
    const val WATCHDOG_INTERVAL_MS = 260L
    const val WATCHDOG_IDLE_TIMEOUT_MS = 5500L
    const val WAKE_WINDOW_DURATION_MS = 8500L
    private const val DTW_MIN_SAMPLES = 8
    private const val DTW_CONTINUOUS_MIN_SAMPLES = 18
    private const val DTW_MAX_TRAIL_AGE_MS = 2200L
    private const val DRAG_MISSING_GRACE_MS = 220L
    private const val HAND_MISSING_FILTER_GRACE_MS = 160L

    fun normalizeAnalogVerticalLevel(y: Float, minY: Float, maxY: Float): Float {
      val clampedMin = minY.coerceIn(0.05f, 0.55f)
      val clampedMax = maxY.coerceIn(clampedMin + 0.18f, 0.95f)
      val span = (clampedMax - clampedMin).coerceAtLeast(0.18f)
      return (1f - ((y - clampedMin) / span)).coerceIn(0f, 1f)
    }
  }

  private val stateLock = Any()

  private val handXFilter = OneEuroFilter(minCutoff = 1.4f, beta = 3.5f)
  private val handYFilter = OneEuroFilter(minCutoff = 1.4f, beta = 3.5f)
  private val faceYawFilter = OneEuroFilter(minCutoff = 1.2f, beta = 0.08f)
  private val facePitchFilter = OneEuroFilter(minCutoff = 1.2f, beta = 0.08f)
  private val analogFilter = OneEuroFilter(minCutoff = 1.1f, beta = 2.0f)

  private val kinematicsFsm = GestureKinematicsFsm()
  private val temporalClassifier = TemporalGestureClassifier()

  @Volatile private var lastAnalyzedAtMs = 0L
  private var fpsWindowStartMs = SystemClock.elapsedRealtime()
  private var fpsFrameCount = 0
  @Volatile private var currentFps = 0

  @Volatile private var lastPresenceActivityMs = SystemClock.elapsedRealtime()
  @Volatile
  var currentStage: PipelineStage =
    if (initialSoftPaused) PipelineStage.SLEEP_USER_PAUSED else PipelineStage.ACTIVE_TRACKING
    private set

  private var lastTriggerAtMs = Long.MIN_VALUE / 4
  private val perGestureLastTriggerMs = mutableMapOf<GestureType, Long>()
  private var lastCustomTriggerAtMs = Long.MIN_VALUE / 4

  @Volatile var isUserSoftPaused: Boolean = initialSoftPaused
    private set

  // Cover & YUV/Optical fallback wave state
  private var coverStartMs = 0L
  private var coverArmed = true
  private var opticalRefractoryUntilMs = 0L
  private var lastOpticalGesture: GestureType? = null

  // Pinch, Drag & Analog state
  private var pinchWasOpen = false
  private var pinchClosedStartMs = 0L
  private var pinchFired = false
  @Volatile private var isPointerDragging = false
  private var dragHandMissingSinceMs = 0L
  private var dragFaceMissingSinceMs = 0L
  private var handMissingSinceMs = 0L
  private var lastPointerMode = PointerMode.OFF
  private var isPinchClosedVisual = false
  private var latestAnalogLevel = 0.5f
  private var latestAnalogEngaged = false
  private var lastAnalogMode = AnalogControlMode.OFF

  // Air Pointer / Head-Pointer / XR Fusion state
  private var latestPointerPos: NormalizedPoint? = null
  @Volatile var pointerOverlayWasVisible: Boolean = false

  // Multi-Feature DTW custom trail buffer & recording state
  private val dtwSampleBuffer = ArrayList<SpatioTemporalSample>(48)
  private val dtwSampleTimestampsMs = ArrayList<Long>(48)
  private var dtwTrailLastMoveMs = 0L
  @Volatile var isRecordingTrail: Boolean = initialRecording
    private set
  private val recordingSampleBuffer = ArrayList<SpatioTemporalSample>(90)

  // Face tracking state
  private var headTurnState = 0
  private var winkStartMs = 0L
  private var winkFired = false

  // Shoulder baseline (from Pose when visible, used to anchor vertical gestures)
  @Volatile private var latestShoulderY = 0.78f
  @Volatile private var latestBodyScale = 0.35f
  @Volatile private var lastPoseBaselineMs = 0L

  // Wake-gesture window
  @Volatile private var wakeUnlockedUntilMs = 0L

  // Shared telemetry snapshot state
  @Volatile var latestHandPoints: List<NormalizedPoint> = emptyList()
  @Volatile var latestSecondaryHandPoints: List<NormalizedPoint> = emptyList()
  @Volatile var latestHandsDetectedCount: Int = 0
  @Volatile var latestPrimaryHandSide: String? = null
  @Volatile var latestHandConnections: List<Pair<Int, Int>> = emptyList()
  @Volatile var latestIsMediaPipeActive: Boolean = false
  @Volatile var latestPredictedRoi: NormalizedRect? = null
  @Volatile var latestYuvCentroid: NormalizedPoint? = null
  @Volatile var latestYuvFgRatio: Float = 0f
  @Volatile var latestStaticPoseLabel: String? = null
  @Volatile var latestTemporalLabel: String? = null
  @Volatile var latestFingerCount: Int? = null
  @Volatile var latestWristAngleDeg: Float = 0f
  @Volatile var latestHandDepthZ: Float = 0f
  @Volatile var latestFaceCenter: NormalizedPoint? = null
  @Volatile var latestFaceYaw: Float = 0f
  @Volatile var latestFacePitch: Float = 0f
  @Volatile var latestFaceRoll: Float = 0f
  @Volatile var latestLeftEye: Float? = null
  @Volatile var latestRightEye: Float? = null
  @Volatile var latestHoldProgress: Float = 0f
  @Volatile var latestPinchRatio: Float = 1f
  @Volatile var latestPinchDistanceCm: Float? = null
  @Volatile var latestPeakVelocity: Float = 0f
  @Volatile var latestMeanLuma: Float = 0.5f
  @Volatile var latestEgoSuppressed: Boolean = false
  @Volatile var lastDetectedGesture: GestureType? = null
  @Volatile var lastCustomName: String? = null
  @Volatile var lastDetectedTimestamp: Long = 0L
  @Volatile var lastDetectedElapsedMs: Long = 0L
  @Volatile var latestFrameWidth: Int = 0
  @Volatile var latestFrameHeight: Int = 0

  fun lastAnalyzedTimeMs(): Long = lastAnalyzedAtMs

  fun isDraggingNow(): Boolean = isPointerDragging

  fun updateFrameMetrics(width: Int, height: Int, egoSuppressed: Boolean) {
    synchronized(stateLock) {
      latestFrameWidth = width
      latestFrameHeight = height
      latestEgoSuppressed = egoSuppressed
    }
  }

  fun updateYuvMetrics(meanLuma: Float, centroid: NormalizedPoint?, fgRatio: Float) {
    synchronized(stateLock) {
      latestMeanLuma = meanLuma
      latestYuvCentroid = centroid
      latestYuvFgRatio = fgRatio
    }
  }

  fun setMediaPipeActive(active: Boolean) {
    synchronized(stateLock) {
      latestIsMediaPipeActive = active
    }
  }

  fun updatePredictedRoi(roi: NormalizedRect?) {
    synchronized(stateLock) {
      latestPredictedRoi = roi
    }
  }

  fun onMediaPipeTransientMiss() {
    synchronized(stateLock) {
      latestPredictedRoi = null
      latestStaticPoseLabel = null
    }
  }

  fun clearMediaPipeMissTelemetry() {
    synchronized(stateLock) {
      latestPredictedRoi = null
      latestSecondaryHandPoints = emptyList()
      latestHandsDetectedCount = 0
      latestPrimaryHandSide = null
      latestTemporalLabel = null
      latestPinchDistanceCm = null
      latestStaticPoseLabel = null
      latestFingerCount = null
      temporalClassifier.reset()
    }
  }

  fun updateMediaPipeTelemetry(
    points21: List<NormalizedPoint>,
    secondaryPoints: List<NormalizedPoint>,
    handsCount: Int,
    handSide: String?,
    connections: List<Pair<Int, Int>>,
    staticPoseLabel: String?,
    fingerCount: Int,
    wristAngleDeg: Float,
    avgZ: Float,
    pinchRatio: Float,
    pinchDistanceCm: Float?,
    handTipX: Float,
    handTipY: Float,
    speed: Float,
    nowMs: Long,
  ) {
    synchronized(stateLock) {
      latestHandPoints = points21
      latestSecondaryHandPoints = secondaryPoints
      latestHandsDetectedCount = handsCount
      latestPrimaryHandSide = handSide
      latestHandConnections = connections
      latestStaticPoseLabel = staticPoseLabel
      latestFingerCount = fingerCount
      latestWristAngleDeg = wristAngleDeg
      latestHandDepthZ = avgZ
      latestPinchRatio = pinchRatio
      latestPinchDistanceCm = pinchDistanceCm
      handXFilter.filter(handTipX, nowMs)
      handYFilter.filter(handTipY, nowMs)
      expirePoseBaselineLocked(nowMs)
      latestPeakVelocity = max(latestPeakVelocity * 0.6f, speed)
    }
  }

  fun updatePosePointsAndConnections(
    points: List<NormalizedPoint>,
    connections: List<Pair<Int, Int>>,
  ) {
    synchronized(stateLock) {
      latestHandPoints = points
      latestHandConnections = connections
    }
  }

  fun updatePosePinchRatio(ratio: Float) {
    synchronized(stateLock) {
      latestPinchRatio = ratio
    }
  }

  fun updateFaceCenter(center: NormalizedPoint?) {
    synchronized(stateLock) {
      latestFaceCenter = center
    }
  }

  fun hasActiveHandOrFace(): Boolean =
    synchronized(stateLock) { latestHandPoints.isNotEmpty() || latestFaceCenter != null }

  fun hasNoHandPoints(): Boolean =
    synchronized(stateLock) { latestHandPoints.isEmpty() }

  fun getHandsDetectedCountSnapshot(): Int =
    synchronized(stateLock) { latestHandsDetectedCount }

  fun getMeanLumaSnapshot(): Float =
    synchronized(stateLock) { latestMeanLuma }

  fun isMediaPipeActiveSnapshot(): Boolean =
    synchronized(stateLock) { latestIsMediaPipeActive }

  fun resetTemporalClassifier() {
    synchronized(stateLock) {
      temporalClassifier.reset()
    }
  }

  fun warmHandTipFilters(x: Float, y: Float, nowMs: Long) {
    synchronized(stateLock) {
      handXFilter.filter(x, nowMs)
      handYFilter.filter(y, nowMs)
      expirePoseBaselineLocked(nowMs)
    }
  }

  fun filterPoseHandTip(rawX: Float, rawY: Float, nowMs: Long): Pair<Float, Float> =
    synchronized(stateLock) {
      handXFilter.filter(rawX, nowMs) to handYFilter.filter(rawY, nowMs)
    }

  fun updateShoulderBaseline(
    leftShoulder: NormalizedPoint?,
    rightShoulder: NormalizedPoint?,
    shoulderYMin: Float?,
    nowMs: Long,
  ) {
    synchronized(stateLock) {
      if (leftShoulder != null && rightShoulder != null) {
        latestBodyScale = hypot(leftShoulder.x - rightShoulder.x, leftShoulder.y - rightShoulder.y)
        lastPoseBaselineMs = nowMs
      }
      if (shoulderYMin != null) {
        latestShoulderY = shoulderYMin
        lastPoseBaselineMs = nowMs
      } else {
        expirePoseBaselineLocked(nowMs)
      }
    }
  }

  private fun expirePoseBaselineLocked(nowMs: Long) {
    if (lastPoseBaselineMs > 0L && nowMs - lastPoseBaselineMs > 4000L) {
      latestShoulderY = 0.78f
      latestBodyScale = 0.35f
      lastPoseBaselineMs = 0L
    }
  }

  fun setUserSoftPaused(
    paused: Boolean,
    settings: CalibrationSettings,
    nowMs: Long,
  ): Boolean {
    val dragEndCallback: (() -> Unit)?
    synchronized(stateLock) {
      isUserSoftPaused = paused
      if (paused) {
        dragEndCallback = prepareEndActivePointerDragLocked(settings.pointerMode)
        pinchClosedStartMs = 0L
        pinchFired = false
        currentStage = PipelineStage.SLEEP_USER_PAUSED
        latestPointerPos = null
        isPinchClosedVisual = false
      } else {
        dragEndCallback = null
        currentStage = PipelineStage.ACTIVE_TRACKING
        refreshWakeWindowLocked(settings, nowMs)
      }
    }
    dragEndCallback?.invoke()
    onSoftPauseChanged(paused)
    if (paused) {
      pointerOverlayWasVisible = false
      onPointerPositionUpdated(null, PointerMode.OFF, false, false)
    }
    return paused
  }

  fun toggleUserSoftPause(settings: CalibrationSettings, nowMs: Long): Boolean =
    setUserSoftPaused(!isUserSoftPaused, settings, nowMs)

  fun enterScreenSleepIfNeeded(
    settings: CalibrationSettings,
    nowMs: Long,
    watchdogIntervalMs: Long,
  ): Boolean {
    val dragEnd: (() -> Unit)?
    val shouldUpdate: Boolean
    val notifyAnalogDisengaged: Boolean
    synchronized(stateLock) {
      val enteringSleep = currentStage != PipelineStage.SLEEP_SCREEN_OFF
      currentStage = PipelineStage.SLEEP_SCREEN_OFF
      dragEnd = prepareEndActivePointerDragLocked(settings.pointerMode)
      pinchClosedStartMs = 0L
      pinchFired = false
      latestPointerPos = null
      isPinchClosedVisual = false
      notifyAnalogDisengaged = latestAnalogEngaged
      latestAnalogEngaged = false
      if (enteringSleep) {
        kinematicsFsm.reset()
        temporalClassifier.reset()
        clearDtwTrailLocked()
        handXFilter.reset()
        handYFilter.reset()
        faceYawFilter.reset()
        facePitchFilter.reset()
        analogFilter.reset()
        handMissingSinceMs = 0L
        latestHandPoints = emptyList()
        latestSecondaryHandPoints = emptyList()
        latestHandsDetectedCount = 0
        latestPrimaryHandSide = null
        latestHandConnections = emptyList()
        latestPredictedRoi = null
        latestFaceCenter = null
        latestHoldProgress = 0f
        latestPeakVelocity = 0f
        latestPinchRatio = 1f
        latestPinchDistanceCm = null
        pinchWasOpen = false
        headTurnState = 0
        winkStartMs = 0L
        winkFired = false
        coverStartMs = 0L
        coverArmed = true
      }
      shouldUpdate = enteringSleep || (nowMs - lastAnalyzedAtMs >= watchdogIntervalMs)
      if (shouldUpdate) {
        lastAnalyzedAtMs = nowMs
      }
    }
    dragEnd?.invoke()
    if (notifyAnalogDisengaged) {
      onAnalogDisengaged()
    }
    if (shouldUpdate) {
      pointerOverlayWasVisible = false
      onPointerPositionUpdated(null, PointerMode.OFF, false, false)
    }
    return shouldUpdate
  }

  fun resetTransientTrackingOnStop(settings: CalibrationSettings, nowMs: Long) {
    val dragEnd: (() -> Unit)?
    val notifyAnalogDisengaged: Boolean
    synchronized(stateLock) {
      dragEnd = prepareEndActivePointerDragLocked(settings.pointerMode)
      pinchClosedStartMs = 0L
      pinchFired = false
      pinchWasOpen = false
      latestPointerPos = null
      isPinchClosedVisual = false
      notifyAnalogDisengaged = latestAnalogEngaged
      latestAnalogEngaged = false
      kinematicsFsm.reset()
      temporalClassifier.reset()
      clearDtwTrailLocked()
      handXFilter.reset()
      handYFilter.reset()
      faceYawFilter.reset()
      facePitchFilter.reset()
      analogFilter.reset()
      handMissingSinceMs = 0L
      latestHandPoints = emptyList()
      latestSecondaryHandPoints = emptyList()
      latestHandsDetectedCount = 0
      latestPrimaryHandSide = null
      latestHandConnections = emptyList()
      latestPredictedRoi = null
      latestFaceCenter = null
      latestHoldProgress = 0f
      latestPeakVelocity = 0f
      latestPinchRatio = 1f
      latestPinchDistanceCm = null
      headTurnState = 0
      winkStartMs = 0L
      winkFired = false
      coverStartMs = 0L
      coverArmed = true
      if (!isUserSoftPaused && currentStage == PipelineStage.REFRACTORY) {
        currentStage = PipelineStage.ACTIVE_TRACKING
      }
      lastAnalyzedAtMs = nowMs
    }
    dragEnd?.invoke()
    if (notifyAnalogDisengaged) {
      onAnalogDisengaged()
    }
    pointerOverlayWasVisible = false
    onPointerPositionUpdated(null, PointerMode.OFF, false, false)
  }

  fun updateStageAndPresence(
    hasMotionSignal: Boolean,
    settings: CalibrationSettings,
    nowMs: Long,
  ) {
    synchronized(stateLock) {
      if (!isUserSoftPaused) {
        if (hasMotionSignal) {
          lastPresenceActivityMs = nowMs
          if (currentStage == PipelineStage.STANDBY_WATCHDOG || currentStage == PipelineStage.SLEEP_USER_PAUSED) {
            currentStage = PipelineStage.ACTIVE_TRACKING
          }
        } else if (
          settings.adaptivePowerWatchdog &&
            latestHandPoints.isEmpty() &&
            latestFaceCenter == null &&
            nowMs - lastPresenceActivityMs > WATCHDOG_IDLE_TIMEOUT_MS
        ) {
          currentStage = PipelineStage.STANDBY_WATCHDOG
        } else if (!settings.adaptivePowerWatchdog && currentStage == PipelineStage.STANDBY_WATCHDOG) {
          currentStage = PipelineStage.ACTIVE_TRACKING
        }
      } else {
        currentStage = PipelineStage.SLEEP_USER_PAUSED
      }
    }
  }

  fun markPresenceActive(nowMs: Long) {
    lastPresenceActivityMs = nowMs
  }

  fun endActivePointerDrag(pointerMode: PointerMode, notifyPointerHidden: Boolean) {
    val dragEndCallback =
      synchronized(stateLock) {
        isPinchClosedVisual = false
        prepareEndActivePointerDragLocked(pointerMode)
      }
    dragEndCallback?.invoke()
    if (notifyPointerHidden) {
      pointerOverlayWasVisible = false
      onPointerPositionUpdated(null, PointerMode.OFF, false, false)
    }
  }

  fun endActivePointerDragForClose(pointerMode: PointerMode) {
    val dragEndCallback =
      synchronized(stateLock) {
        isPinchClosedVisual = false
        prepareEndActivePointerDragLocked(pointerMode).also {
          latestPointerPos = null
        }
      }
    runCatching { dragEndCallback?.invoke() }
    pointerOverlayWasVisible = false
    runCatching { onPointerPositionUpdated(null, PointerMode.OFF, false, false) }
  }

  fun cancelActivePointerDrag(pointerMode: PointerMode, isClosed: Boolean) {
    val posSnapshot: NormalizedPoint?
    val pinching: Boolean
    synchronized(stateLock) {
      isPointerDragging = false
      pinchWasOpen = false
      pinchClosedStartMs = 0L
      pinchFired = false
      posSnapshot = latestPointerPos
      pinching = isPinchClosedVisual
    }
    if (!isClosed) {
      pointerOverlayWasVisible = posSnapshot != null && pointerMode != PointerMode.OFF
      onPointerPositionUpdated(posSnapshot, pointerMode, pinching, false)
    }
  }

  fun clearPointerUiOnNoNeural(settings: CalibrationSettings, isClosed: Boolean) {
    val dragEnd: (() -> Unit)?
    val hadActiveUiState: Boolean
    val notifyAnalogDisengaged: Boolean
    synchronized(stateLock) {
      hadActiveUiState =
        isPointerDragging ||
          latestPointerPos != null ||
          isPinchClosedVisual ||
          latestAnalogEngaged ||
          pointerOverlayWasVisible
      dragEnd = prepareEndActivePointerDragLocked(settings.pointerMode)
      latestPointerPos = null
      isPinchClosedVisual = false
      notifyAnalogDisengaged = latestAnalogEngaged
      latestAnalogEngaged = false
      analogFilter.reset()
    }
    dragEnd?.invoke()
    if (notifyAnalogDisengaged) {
      onAnalogDisengaged()
    }
    if (!isClosed && (hadActiveUiState || dragEnd != null)) {
      pointerOverlayWasVisible = false
      onPointerPositionUpdated(null, PointerMode.OFF, false, false)
    }
  }

  fun dispatchPointerSnapshotIfVisible(settings: CalibrationSettings, nowMs: Long) {
    val pointerSnapshot: NormalizedPoint?
    val pinchingSnapshot: Boolean
    val draggingSnapshot: Boolean
    val pointerVisible: Boolean
    synchronized(stateLock) {
      pointerVisible =
        !isUserSoftPaused &&
          !isWakeLocked(settings, nowMs) &&
          settings.pointerMode != PointerMode.OFF
      pointerSnapshot = latestPointerPos
      pinchingSnapshot = isPinchClosedVisual
      draggingSnapshot = isPointerDragging
    }
    val visibleCursor = if (pointerVisible) pointerSnapshot else null
    pointerOverlayWasVisible = visibleCursor != null
    onPointerPositionUpdated(
      visibleCursor,
      settings.pointerMode,
      pinchingSnapshot,
      draggingSnapshot,
    )
  }

  fun setRecordingMode(recording: Boolean) {
    synchronized(stateLock) {
      isRecordingTrail = recording
      if (recording) {
        recordingSampleBuffer.clear()
      }
    }
    if (recording) {
      onRecordingPointsUpdated(emptyList(), emptyList())
    }
  }

  fun getRecordedTrajectory(): Pair<List<NormalizedPoint>, List<SpatioTemporalSample>> {
    val samples = synchronized(stateLock) { recordingSampleBuffer.toList() }
    return samples.map { NormalizedPoint(it.x, it.y) } to samples
  }

  fun evaluateOpticalCover(
    yuvResult: YuvSegmentationResult?,
    hardwareProximityNear: Boolean,
    settings: CalibrationSettings,
    nowMs: Long,
  ): Float {
    var proximityRatio = 0f
    var shouldEmitCover = false
    synchronized(stateLock) {
      if (yuvResult?.isCovered == true && settings.enableOpticalEngine && !isRecordingTrail) {
        if (coverStartMs == 0L) coverStartMs = nowMs
        val elapsed = nowMs - coverStartMs
        proximityRatio = (elapsed / 300f).coerceIn(0f, 1f)
        if (coverArmed && elapsed >= 260L) {
          coverArmed = false
          shouldEmitCover = true
        }
      } else {
        coverStartMs = 0L
        coverArmed = true
      }
    }
    if (shouldEmitCover) {
      tryEmitGesture(
        RawGestureDetection(
          gesture = GestureType.PROXIMITY_COVER,
          source = DetectionSource.YUV_CHROMA,
          confidence = if (hardwareProximityNear) 0.98f else 0.92f,
        ),
        settings,
        nowMs,
      )
    }
    return proximityRatio
  }

  fun evaluateOpticalCoverAndWave(
    yuvResult: YuvSegmentationResult?,
    egoSuppressed: Boolean,
    willRunNeuralHandThisFrame: Boolean,
    hardwareProximityNear: Boolean,
    settings: CalibrationSettings,
    nowMs: Long,
    onClearOpticalTrail: () -> Unit = {},
  ): Float {
    val proximityRatio = evaluateOpticalCover(yuvResult, hardwareProximityNear, settings, nowMs)
    if (!willRunNeuralHandThisFrame) {
      maybeEmitOpticalWaveFallback(yuvResult, egoSuppressed, settings, nowMs, onClearOpticalTrail)
    }
    return proximityRatio
  }

  fun maybeEmitOpticalWaveFallback(
    yuvResult: YuvSegmentationResult?,
    egoSuppressed: Boolean,
    settings: CalibrationSettings,
    nowMs: Long,
    onClearOpticalTrail: () -> Unit = {},
  ) {
    val (candidate, isOppositeReturn, dispMag) =
      synchronized(stateLock) {
        if (yuvResult == null) {
          return
        }
        val eligible =
          !isUserSoftPaused &&
            !isWakeLocked(settings, nowMs) &&
            !yuvResult.isCovered &&
            !egoSuppressed &&
            settings.enableOpticalEngine &&
            !isRecordingTrail &&
            yuvResult.rawCentroidMoved &&
            latestHandPoints.isEmpty() &&
            settings.pointerMode == PointerMode.OFF &&
            yuvResult.motionEnergy > 0.19f
        if (!eligible) {
          return
        }
        val dx = yuvResult.motionDx
        val dy = yuvResult.motionDy
        val absDx = abs(dx)
        val absDy = abs(dy)
        val waveThreshold = 0.32f - (settings.sensitivity * 0.14f)
        val picked =
          when {
            absDx > waveThreshold && absDx > absDy * 1.38f ->
              if (dx > 0f) GestureType.SWIPE_RIGHT else GestureType.SWIPE_LEFT
            absDy > waveThreshold && absDy > absDx * 1.38f ->
              if (dy < 0f) GestureType.SWIPE_UP else GestureType.SWIPE_DOWN
            else -> null
          } ?: return
        val opposite =
          nowMs < opticalRefractoryUntilMs && isOppositeGesture(picked, lastOpticalGesture)
        Triple(picked, opposite, max(absDx, absDy))
      }

    onClearOpticalTrail()
    if (!isOppositeReturn) {
      val source =
        if (settings.enableYuvSegmentation) DetectionSource.YUV_CHROMA
        else DetectionSource.OPTICAL_FLOW
      val emitted =
        tryEmitGesture(
          RawGestureDetection(
            gesture = candidate,
            source = source,
            confidence = min(0.96f, 0.68f + dispMag),
          ),
          settings,
          nowMs,
        )
      if (emitted) {
        synchronized(stateLock) {
          lastOpticalGesture = candidate
          opticalRefractoryUntilMs = nowMs + 500L
        }
      }
    }
  }

  fun onPoseHandMissing(settings: CalibrationSettings, nowMs: Long) {
    resetHandTrackingOutputs(settings, nowMs)
  }

  fun resetHandTrackingOutputs(settings: CalibrationSettings, nowMs: Long) {
    var pendingDtwMatch: Pair<CustomGestureTemplate, Float>? = null
    val dragEndCallback: (() -> Unit)?
    val notifyAnalogDisengaged: Boolean
    synchronized(stateLock) {
      if (handMissingSinceMs == 0L) {
        handMissingSinceMs = nowMs
      }
      val missingDurationMs = (nowMs - handMissingSinceMs).coerceAtLeast(0L)

      latestPredictedRoi = null
      latestStaticPoseLabel = null
      notifyAnalogDisengaged = latestAnalogEngaged
      latestAnalogEngaged = false

      val graceSupported =
        settings.pointerMode == PointerMode.HAND_POINTER ||
          settings.pointerMode == PointerMode.HEAD_HAND_FUSION
      if (isPointerDragging && graceSupported) {
        if (dragHandMissingSinceMs == 0L) {
          dragHandMissingSinceMs = nowMs
        }
        val withinDragGrace = nowMs - dragHandMissingSinceMs < DRAG_MISSING_GRACE_MS
        if (withinDragGrace) {
          isPinchClosedVisual = true
          dragEndCallback = null
        } else {
          isPinchClosedVisual = false
          analogFilter.reset()
          handXFilter.reset()
          handYFilter.reset()
          dragEndCallback =
            prepareEndActivePointerDragLocked(settings.pointerMode).also {
              if (settings.pointerMode == PointerMode.HAND_POINTER) {
                latestPointerPos = null
              }
            }
        }
      } else {
        isPinchClosedVisual = false
        analogFilter.reset()
        if (missingDurationMs >= HAND_MISSING_FILTER_GRACE_MS) {
          handXFilter.reset()
          handYFilter.reset()
        }
        dragEndCallback = prepareEndActivePointerDragLocked(settings.pointerMode)
        if (settings.pointerMode == PointerMode.HAND_POINTER || settings.pointerMode == PointerMode.OFF) {
          latestPointerPos = null
        }
      }

      if (missingDurationMs >= HAND_MISSING_FILTER_GRACE_MS) {
        latestHandPoints = emptyList()
        latestSecondaryHandPoints = emptyList()
        latestHandsDetectedCount = 0
        latestPrimaryHandSide = null
        latestHandConnections = emptyList()
        latestPinchDistanceCm = null
        latestTemporalLabel = null
        latestFingerCount = null
        temporalClassifier.reset()
        kinematicsFsm.reset()
        latestHoldProgress = 0f
        latestPeakVelocity = 0f
        latestPinchRatio = 1f
        if (!isPointerDragging) {
          pinchWasOpen = false
        }
        if (currentStage == PipelineStage.REFRACTORY) {
          currentStage = PipelineStage.ACTIVE_TRACKING
        }

        // Evaluate any pending completed DTW trail once hand truly exited the frame
        pruneExpiredDtwSamplesLocked(nowMs)
        val templates = customTemplatesProvider()
        if (
          !isUserSoftPaused &&
            !isWakeLocked(settings, nowMs) &&
            templates.any { it.enabled } &&
            dtwSampleBuffer.size >= DTW_MIN_SAMPLES &&
            isCustomDtwCandidateLocked(templates) &&
            nowMs - lastCustomTriggerAtMs > settings.cooldownMs
        ) {
          val match =
            DtwGestureEngine.matchSpatioTemporalTemplate(
              rawSamples = dtwSampleBuffer,
              templates = templates,
              sensitivity = settings.dtwSensitivity,
              mirrorHorizontal = settings.mirrorHorizontal,
            )
          if (match != null) {
            lastCustomTriggerAtMs = nowMs
            lastTriggerAtMs = nowMs
            lastDetectedGesture = null
            lastCustomName = match.template.name
            lastDetectedTimestamp = System.currentTimeMillis()
            lastDetectedElapsedMs = nowMs
            refreshWakeWindowLocked(settings, nowMs)
            pendingDtwMatch = match.template to match.confidence
          }
        }
        clearDtwTrailLocked()
      }
    }
    dragEndCallback?.invoke()
    if (notifyAnalogDisengaged) {
      onAnalogDisengaged()
    }
    pendingDtwMatch?.let { (tpl, conf) -> onCustomGestureDetected(tpl, conf) }
  }

  fun processHandFrame(
    frame: NormalizedHandFrame,
    settings: CalibrationSettings,
    nowMs: Long,
  ) {
    synchronized(stateLock) {
      handMissingSinceMs = 0L
    }
    val smoothX = frame.smoothX
    val smoothY = frame.smoothY

    val sample =
      SpatioTemporalSample(
        x = smoothX,
        y = smoothY,
        z = frame.avgZ,
        pinchOpenness = frame.pinchRatio,
        wristAngleRad = frame.wristAngleRad,
        velocity = frame.speed,
      )

    if (isRecordingTrail) {
      var recordingSnapshot: Pair<List<NormalizedPoint>, List<SpatioTemporalSample>>? = null
      synchronized(stateLock) {
        latestHoldProgress = 0f
        val prevRec = recordingSampleBuffer.lastOrNull()
        if (prevRec == null || hypot(smoothX - prevRec.x, smoothY - prevRec.y) > 0.012f) {
          if (recordingSampleBuffer.size < 90) {
            recordingSampleBuffer.add(sample)
            recordingSnapshot =
              recordingSampleBuffer.map { NormalizedPoint(it.x, it.y) } to
                recordingSampleBuffer.toList()
          }
        }
      }
      recordingSnapshot?.let { (pts, samples) -> onRecordingPointsUpdated(pts, samples) }
      return
    }

    // Soft-Pause: only permit static/palm gesture if mapped to TOGGLE_DETECTOR_PAUSE
    if (isUserSoftPaused) {
      frame.stableStaticGesture?.let { st ->
        if (actionForGestureProvider(st) == DeviceAction.TOGGLE_DETECTOR_PAUSE) {
          tryEmitGesture(
            RawGestureDetection(st, frame.source, 0.95f),
            settings,
            nowMs,
          )
        }
      }
      if (actionForGestureProvider(GestureType.PALM_HOLD) == DeviceAction.TOGGLE_DETECTOR_PAUSE) {
        val fsmOut =
          synchronized(stateLock) {
            kinematicsFsm.update(
              x = smoothX,
              y = smoothY,
              shoulderY = latestShoulderY,
              bodyScale = latestBodyScale,
              sensitivity = settings.sensitivity,
              holdDurationMs = settings.holdDurationMs,
              nowMs = nowMs,
              allowSwipes = false,
            )
          }
        val fingersOk = !frame.enforcePalmHoldFingerGate || frame.fingerCount >= 3
        synchronized(stateLock) {
          latestHoldProgress = if (fingersOk) fsmOut.holdProgress else 0f
        }
        if (fsmOut.detectedGesture == GestureType.PALM_HOLD && fingersOk) {
          tryEmitGesture(
            RawGestureDetection(GestureType.PALM_HOLD, frame.source, fsmOut.confidence),
            settings,
            nowMs,
          )
        }
      } else {
        synchronized(stateLock) {
          latestHoldProgress = 0f
        }
      }
      return
    }

    val modeChangeDragEnd =
      synchronized(stateLock) {
        val prevMode = lastPointerMode
        lastPointerMode = settings.pointerMode
        if (prevMode != settings.pointerMode) {
          pinchClosedStartMs = 0L
          pinchFired = false
        }
        if (prevMode != settings.pointerMode && isPointerDragging) {
          prepareEndActivePointerDragLocked(prevMode)
        } else {
          null
        }
      }
    modeChangeDragEnd?.invoke()

    val wakeLocked = synchronized(stateLock) { isWakeLocked(settings, nowMs) }

    // XR Gaze + Pinch Fusion Mode & Direct Hand Air Pointer Mode
    if (
      !wakeLocked &&
        (settings.pointerMode == PointerMode.HEAD_HAND_FUSION ||
          settings.pointerMode == PointerMode.HAND_POINTER)
    ) {
      val mode = settings.pointerMode
      val cursor: NormalizedPoint? =
        if (mode == PointerMode.HAND_POINTER) {
          val cursorX = ((smoothX - 0.5f) * 1.8f + 0.5f).coerceIn(0.02f, 0.98f)
          val cursorY = ((smoothY - 0.45f) * 1.8f + 0.5f).coerceIn(0.02f, 0.98f)
          NormalizedPoint(cursorX, cursorY).also { newCursor ->
            synchronized(stateLock) {
              val prev = latestPointerPos
              if (prev == null || hypot(newCursor.x - prev.x, newCursor.y - prev.y) > 0.015f) {
                refreshWakeWindowLocked(settings, nowMs)
              }
              latestPointerPos = newCursor
            }
          }
        } else {
          synchronized(stateLock) { latestPointerPos }
        }

      synchronized(stateLock) {
        dragHandMissingSinceMs = 0L
        latestHoldProgress = 0f
      }

      if (cursor != null && (mode == PointerMode.HAND_POINTER || frame.hasPinchDistance)) {
        updatePointerPinchInteraction(
          cursor = cursor,
          pointerMode = mode,
          isClosedPinch = frame.isPinched,
          isOpenPinch = frame.isOpenPinch,
          settings = settings,
          nowMs = nowMs,
        )
      } else {
        val dragEndCallback =
          synchronized(stateLock) {
            isPinchClosedVisual = false
            prepareEndActivePointerDragLocked(mode)
          }
        dragEndCallback?.invoke()
      }
      return
    } else {
      val dragEndCallback =
        synchronized(stateLock) {
          isPinchClosedVisual = false
          if (settings.pointerMode == PointerMode.OFF || wakeLocked) {
            if (settings.pointerMode == PointerMode.OFF || settings.pointerMode == PointerMode.HAND_POINTER) {
              latestPointerPos = null
            }
          }
          if (!wakeLocked && settings.pointerMode == PointerMode.HEAD_POINTER) {
            latestHoldProgress = 0f
            kinematicsFsm.reset()
            temporalClassifier.reset()
            clearDtwTrailLocked()
          }
          prepareEndActivePointerDragLocked(settings.pointerMode)
        }
      dragEndCallback?.invoke()
      if (!wakeLocked && settings.pointerMode == PointerMode.HEAD_POINTER) {
        return
      }
    }

    // Continuous Analog Modes (gated by Wake Guard when locked; reset filter on disengage/mode switch)
    synchronized(stateLock) {
      if (lastAnalogMode != settings.analogControlMode) {
        analogFilter.reset()
        lastAnalogMode = settings.analogControlMode
      }
    }
    var analogActiveForFrame = false
    var analogDisengagedNow = false
    if (!wakeLocked) {
      when (settings.analogControlMode) {
        AnalogControlMode.ROTARY_VOLUME -> {
          if (frame.supportsRotaryKnob && (frame.fingerCount >= 2 || frame.isPinched)) {
            analogActiveForFrame = true
            val smoothedKnob =
              synchronized(stateLock) {
                latestAnalogEngaged = true
                refreshWakeWindowLocked(settings, nowMs)
                val rawKnob = ((frame.wristAngleDeg + 55f) / 110f).coerceIn(0f, 1f)
                analogFilter.filter(rawKnob, nowMs).coerceIn(0f, 1f).also {
                  latestAnalogLevel = it
                }
              }
            onAnalogLevelChanged(AnalogControlMode.ROTARY_VOLUME, smoothedKnob)
          } else {
            synchronized(stateLock) {
              if (latestAnalogEngaged) {
                analogFilter.reset()
                analogDisengagedNow = true
              }
              latestAnalogEngaged = false
            }
          }
        }
        AnalogControlMode.VOLUME,
        AnalogControlMode.BRIGHTNESS -> {
          val smoothedLevel =
            synchronized(stateLock) {
              val inPosture = frame.isPinched || smoothY < latestShoulderY - 0.08f
              if (inPosture) {
                latestAnalogEngaged = true
                refreshWakeWindowLocked(settings, nowMs)
                val rawLevel =
                  normalizeAnalogVerticalLevel(smoothY, settings.analogMinY, settings.analogMaxY)
                analogFilter.filter(rawLevel, nowMs).coerceIn(0f, 1f).also {
                  latestAnalogLevel = it
                }
              } else {
                if (latestAnalogEngaged) {
                  analogFilter.reset()
                  analogDisengagedNow = true
                }
                latestAnalogEngaged = false
                null
              }
            }
          if (smoothedLevel != null) {
            analogActiveForFrame = true
            onAnalogLevelChanged(settings.analogControlMode, smoothedLevel)
          }
        }
        AnalogControlMode.OFF -> {
          synchronized(stateLock) {
            if (latestAnalogEngaged) {
              analogFilter.reset()
              analogDisengagedNow = true
            }
            latestAnalogEngaged = false
          }
        }
      }
    } else {
      synchronized(stateLock) {
        if (latestAnalogEngaged) {
          analogFilter.reset()
          analogDisengagedNow = true
        }
        latestAnalogEngaged = false
      }
    }
    if (analogDisengagedNow) {
      onAnalogDisengaged()
    }
    if (analogActiveForFrame) {
      synchronized(stateLock) {
        kinematicsFsm.reset()
        temporalClassifier.reset()
        clearDtwTrailLocked()
        latestHoldProgress = 0f
        latestTemporalLabel = null
      }
      return
    }

    // Bimanual 2-Hand Gestures (Spread / Pinch)
    if (frame.bimanualGesture != null && settings.enableBimanualGestures) {
      val emitted =
        tryEmitGesture(
          RawGestureDetection(
            gesture = frame.bimanualGesture,
            source = DetectionSource.BIMANUAL_21,
            confidence = 0.94f,
          ),
          settings,
          nowMs,
        )
      if (emitted) {
        synchronized(stateLock) {
          temporalClassifier.reset()
          kinematicsFsm.reset()
        }
        return
      }
    }

    // Pure-Kotlin Temporal Sequence Classifier (WAVE_SHAKE & noise rejection)
    if (frame.supportsTemporalClassifier && settings.enableTemporalClassifier) {
      val temporalResult =
        synchronized(stateLock) {
          temporalClassifier.update(
            TemporalGestureClassifier.TemporalFrame(
              timeMs = nowMs,
              x = smoothX,
              y = smoothY,
              z = frame.avgZ,
              palmSpan = frame.palmSpan,
              pinchRatio = frame.pinchRatio,
              wristAngleRad = frame.wristAngleRad,
              fingerCount = frame.fingerCount,
            ),
            sensitivity = settings.sensitivity,
          )
        }
      synchronized(stateLock) {
        latestTemporalLabel = temporalResult.label
      }
      if (temporalResult.gesture != null) {
        val emitted =
          tryEmitGesture(
            RawGestureDetection(
              gesture = temporalResult.gesture,
              source = DetectionSource.TEMPORAL_SEQ,
              confidence = temporalResult.confidence,
            ),
            settings,
            nowMs,
          )
        if (emitted) {
          synchronized(stateLock) {
            kinematicsFsm.reset()
            clearDtwTrailLocked()
          }
          return
        }
      }
    } else if (frame.supportsTemporalClassifier) {
      synchronized(stateLock) {
        latestTemporalLabel = null
      }
    }

    // Z-Axis Air Push trigger
    if (frame.airPushDetected) {
      val emitted =
        tryEmitGesture(
          RawGestureDetection(
            gesture = GestureType.AIR_PUSH,
            source = frame.source,
            confidence = 0.93f,
          ),
          settings,
          nowMs,
        )
      if (emitted) return
    }

    // Static 21-point 3D micro-gestures (Fist, Peace V, 3 Fingers, OK, Thumbs Up/Down)
    if (frame.stableStaticGesture != null && frame.speed < 0.7f) {
      val emitted =
        tryEmitGesture(
          RawGestureDetection(
            gesture = frame.stableStaticGesture,
            source = frame.source,
            confidence = 0.95f,
          ),
          settings,
          nowMs,
        )
      if (emitted) return
    }

    // Multi-Feature Spatio-Temporal DTW buffer (sliding max-age window + prefix guard + mirror alignment)
    val templates = customTemplatesProvider()
    val hasActiveTemplates = !wakeLocked && templates.any { it.enabled }
    var dtwMatch: Pair<CustomGestureTemplate, Float>? = null
    synchronized(stateLock) {
      if (hasActiveTemplates) {
        pruneExpiredDtwSamplesLocked(nowMs)
        val prevSample = dtwSampleBuffer.lastOrNull()
        val moved = prevSample == null || hypot(smoothX - prevSample.x, smoothY - prevSample.y) > 0.014f
        if (moved) {
          appendDtwSampleLocked(sample, nowMs)
          dtwTrailLastMoveMs = nowMs
          if (
            dtwSampleBuffer.size >= DTW_CONTINUOUS_MIN_SAMPLES &&
              isCustomDtwCandidateLocked(templates) &&
              nowMs - lastCustomTriggerAtMs > settings.cooldownMs
          ) {
            val continuousMatch =
              DtwGestureEngine.matchSpatioTemporalTemplate(
                rawSamples = dtwSampleBuffer,
                templates = templates,
                sensitivity = settings.dtwSensitivity,
                mirrorHorizontal = settings.mirrorHorizontal,
              )
            if (
              continuousMatch != null &&
                continuousMatch.confidence >= 0.80f &&
                !DtwGestureEngine.matchesPrefixOfAnotherTemplate(
                  rawSamples = dtwSampleBuffer,
                  excludeTemplateId = continuousMatch.template.id,
                  templates = templates,
                  sensitivity = settings.dtwSensitivity,
                  mirrorHorizontal = settings.mirrorHorizontal,
                )
            ) {
              clearDtwTrailLocked()
              kinematicsFsm.reset()
              lastCustomTriggerAtMs = nowMs
              lastTriggerAtMs = nowMs
              lastDetectedGesture = null
              lastCustomName = continuousMatch.template.name
              lastDetectedTimestamp = System.currentTimeMillis()
              lastDetectedElapsedMs = nowMs
              refreshWakeWindowLocked(settings, nowMs)
              dtwMatch = continuousMatch.template to continuousMatch.confidence
            }
          }
        } else if (dtwSampleBuffer.isNotEmpty() && nowMs - dtwTrailLastMoveMs > 190L) {
          if (
            dtwSampleBuffer.size >= DTW_MIN_SAMPLES &&
              isCustomDtwCandidateLocked(templates) &&
              nowMs - lastCustomTriggerAtMs > settings.cooldownMs
          ) {
            val match =
              DtwGestureEngine.matchSpatioTemporalTemplate(
                rawSamples = dtwSampleBuffer,
                templates = templates,
                sensitivity = settings.dtwSensitivity,
                mirrorHorizontal = settings.mirrorHorizontal,
              )
            if (match != null) {
              clearDtwTrailLocked()
              kinematicsFsm.reset()
              lastCustomTriggerAtMs = nowMs
              lastTriggerAtMs = nowMs
              lastDetectedGesture = null
              lastCustomName = match.template.name
              lastDetectedTimestamp = System.currentTimeMillis()
              lastDetectedElapsedMs = nowMs
              refreshWakeWindowLocked(settings, nowMs)
              dtwMatch = match.template to match.confidence
            }
          }
          if (dtwMatch == null) {
            clearDtwTrailLocked()
          }
        }
      } else if (dtwSampleBuffer.isNotEmpty()) {
        clearDtwTrailLocked()
      }
    }
    dtwMatch?.let { (tpl, conf) ->
      onCustomGestureDetected(tpl, conf)
      return
    }

    // Kinematic FSM for fast directional swipes & open palm hold
    val fsmOutput =
      synchronized(stateLock) {
        kinematicsFsm.update(
          x = smoothX,
          y = smoothY,
          shoulderY = latestShoulderY,
          bodyScale = latestBodyScale,
          sensitivity = settings.sensitivity,
          holdDurationMs = settings.holdDurationMs,
          nowMs = nowMs,
        )
      }

    val palmHoldAllowed = !frame.enforcePalmHoldFingerGate || frame.fingerCount >= 3
    synchronized(stateLock) {
      latestHoldProgress = if (palmHoldAllowed) fsmOutput.holdProgress else 0f
      latestPeakVelocity = fsmOutput.peakVelocity
      if (!isUserSoftPaused) {
        currentStage =
          when (fsmOutput.state) {
            GestureKinematicsFsm.State.REFRACTORY_RETURN -> PipelineStage.REFRACTORY
            else -> PipelineStage.ACTIVE_TRACKING
          }
      }
    }

    if (fsmOutput.detectedGesture != null) {
      if (fsmOutput.detectedGesture == GestureType.PALM_HOLD && !palmHoldAllowed) {
        // Static Fist / Thumbs gestures handle closed-hand holds cleanly
      } else {
        val isBuildingCurve =
          synchronized(stateLock) {
            hasActiveTemplates &&
              ((dtwSampleBuffer.size >= 5 &&
                DtwGestureEngine.hasEarlyCurvatureOrCorner(
                  dtwSampleBuffer.map { NormalizedPoint(it.x, it.y) },
                )) ||
                (dtwSampleBuffer.size >= DTW_MIN_SAMPLES &&
                  isCustomDtwCandidateLocked(templates)))
          }
        if (!isBuildingCurve) {
          val emitted =
            tryEmitGesture(
              RawGestureDetection(
                gesture = fsmOutput.detectedGesture,
                source = frame.source,
                confidence = fsmOutput.confidence,
              ),
              settings,
              nowMs,
            )
          if (emitted) {
            synchronized(stateLock) { clearDtwTrailLocked() }
            return
          }
        }
      }
    }

    // Discrete Pinch Tap: fire cleanly on pinch-to-open release and always suppress OK_SIGN pose
    val deferPinchForOkSign = frame.staticPose == GestureType.OK_SIGN
    if (frame.hasPinchDistance && fsmOutput.peakVelocity < 0.7f && !deferPinchForOkSign) {
      val shouldEmitPinch =
        synchronized(stateLock) {
          if (frame.isOpenPinch) {
            val releasedQuickPinch =
              pinchWasOpen &&
                pinchClosedStartMs > 0L &&
                !pinchFired &&
                nowMs - pinchClosedStartMs in 60L..480L
            pinchWasOpen = true
            pinchClosedStartMs = 0L
            pinchFired = false
            releasedQuickPinch
          } else if (pinchWasOpen && frame.isPinched) {
            if (pinchClosedStartMs == 0L) {
              pinchClosedStartMs = nowMs
            } else if (nowMs - pinchClosedStartMs > 480L) {
              // Exceeded discrete tap dwell; disqualify so later release won't trigger late tap
              pinchFired = true
            }
            false
          } else {
            false
          }
        }
      if (shouldEmitPinch) {
        tryEmitGesture(
          RawGestureDetection(
            gesture = GestureType.PINCH_TAP,
            source = frame.source,
            confidence = frame.pinchConfidence,
          ),
          settings,
          nowMs,
        )
      }
    } else if (deferPinchForOkSign) {
      synchronized(stateLock) {
        pinchClosedStartMs = 0L
        pinchFired = false
      }
    }
  }

  private fun updatePointerPinchInteraction(
    cursor: NormalizedPoint,
    pointerMode: PointerMode,
    isClosedPinch: Boolean,
    isOpenPinch: Boolean,
    settings: CalibrationSettings,
    nowMs: Long,
  ) {
    var actionToInvoke: (() -> Unit)? = null
    synchronized(stateLock) {
      if (isOpenPinch) {
        if (isPointerDragging) {
          isPointerDragging = false
          refreshWakeWindowLocked(settings, nowMs)
          actionToInvoke = { onPointerDragEnd(cursor, pointerMode) }
        } else if (
          pinchWasOpen &&
            pinchClosedStartMs > 0L &&
            !pinchFired &&
            nowMs - pinchClosedStartMs in 60L until 360L
        ) {
          pinchFired = true
          refreshWakeWindowLocked(settings, nowMs)
          actionToInvoke = { onPointerTap(cursor, pointerMode) }
        }
        pinchWasOpen = true
        pinchClosedStartMs = 0L
        pinchFired = false
      } else if (isPointerDragging) {
        // Maintain active drag seamlessly through hysteresis dead-band until clearly opened (> isOpenPinch)
        refreshWakeWindowLocked(settings, nowMs)
        actionToInvoke = { onPointerDragMove(cursor, pointerMode) }
      } else if (isClosedPinch && pinchWasOpen) {
        if (pinchClosedStartMs == 0L) {
          pinchClosedStartMs = nowMs
        } else if (nowMs - pinchClosedStartMs >= 360L) {
          isPointerDragging = true
          pinchFired = true
          refreshWakeWindowLocked(settings, nowMs)
          actionToInvoke = { onPointerDragStart(cursor, pointerMode) }
        }
      }
      isPinchClosedVisual = !isOpenPinch && (isClosedPinch || isPointerDragging)
    }
    actionToInvoke?.invoke()
  }

  private fun prepareEndActivePointerDragLocked(pointerMode: PointerMode): (() -> Unit)? {
    dragHandMissingSinceMs = 0L
    dragFaceMissingSinceMs = 0L
    if (!isPointerDragging) {
      return null
    }
    isPointerDragging = false
    pinchClosedStartMs = 0L
    pinchFired = false
    val cursor = latestPointerPos ?: NormalizedPoint(0.5f, 0.5f)
    return { onPointerDragEnd(cursor, pointerMode) }
  }

  fun onNoFaceDetected(
    settings: CalibrationSettings,
    nowMs: Long = SystemClock.elapsedRealtime(),
  ) {
    val dragEndCallback: (() -> Unit)?
    synchronized(stateLock) {
      latestFaceCenter = null
      latestFaceYaw = 0f
      latestFacePitch = 0f
      latestFaceRoll = 0f
      latestLeftEye = null
      latestRightEye = null
      headTurnState = 0
      winkStartMs = 0L
      winkFired = false
      faceYawFilter.reset()
      facePitchFilter.reset()
      if (
        settings.pointerMode == PointerMode.HEAD_POINTER ||
          settings.pointerMode == PointerMode.HEAD_HAND_FUSION
      ) {
        if (isPointerDragging) {
          if (dragFaceMissingSinceMs == 0L) {
            dragFaceMissingSinceMs = nowMs
          }
          dragEndCallback =
            if (nowMs - dragFaceMissingSinceMs >= DRAG_MISSING_GRACE_MS) {
              prepareEndActivePointerDragLocked(settings.pointerMode).also {
                latestPointerPos = null
              }
            } else {
              null
            }
        } else {
          dragEndCallback = null
          latestPointerPos = null
        }
      } else {
        dragEndCallback = null
      }
    }
    dragEndCallback?.invoke()
  }

  fun filterFaceAngles(rawYaw: Float, rawPitch: Float, nowMs: Long): Pair<Float, Float> =
    synchronized(stateLock) {
      faceYawFilter.filter(rawYaw, nowMs) to facePitchFilter.filter(rawPitch, nowMs)
    }

  fun handleFaceSignals(
    yaw: Float,
    pitch: Float,
    roll: Float,
    leftEye: Float?,
    rightEye: Float?,
    settings: CalibrationSettings,
    nowMs: Long,
  ) {
    val wakeLocked: Boolean
    synchronized(stateLock) {
      dragFaceMissingSinceMs = 0L
      latestFaceYaw = yaw
      latestFacePitch = pitch
      latestFaceRoll = roll
      latestLeftEye = leftEye
      latestRightEye = rightEye
      wakeLocked = isWakeLocked(settings, nowMs)
    }

    if (
      !isUserSoftPaused &&
        !wakeLocked &&
        (settings.pointerMode == PointerMode.HEAD_POINTER ||
          settings.pointerMode == PointerMode.HEAD_HAND_FUSION)
    ) {
      val cursorX = (0.5f + (yaw / 22f) * 0.48f).coerceIn(0.02f, 0.98f)
      val cursorY = (0.5f - (pitch / 16f) * 0.48f).coerceIn(0.02f, 0.98f)
      val cursor = NormalizedPoint(cursorX, cursorY)
      synchronized(stateLock) {
        val prev = latestPointerPos
        if (prev == null || hypot(cursor.x - prev.x, cursor.y - prev.y) > 0.015f) {
          refreshWakeWindowLocked(settings, nowMs)
        }
        latestPointerPos = cursor
      }

      if (settings.pointerMode == PointerMode.HEAD_POINTER && leftEye != null && rightEye != null) {
        val isWinking =
          (leftEye < 0.24f && rightEye > 0.60f) || (rightEye < 0.24f && leftEye > 0.60f)
        val fireTap =
          synchronized(stateLock) {
            if (isWinking) {
              if (winkStartMs == 0L) winkStartMs = nowMs
              if (!winkFired && nowMs - winkStartMs >= 240L) {
                winkFired = true
                refreshWakeWindowLocked(settings, nowMs)
                true
              } else {
                false
              }
            } else {
              winkStartMs = 0L
              winkFired = false
              false
            }
          }
        if (fireTap) {
          onPointerTap(cursor, PointerMode.HEAD_POINTER)
        }
      }
      return
    }

    if (!settings.enableFaceEngine) return

    val yawThreshold = 30f - (settings.sensitivity * 12f)
    val turnGesture: GestureType? =
      synchronized(stateLock) {
        if (abs(yaw) < yawThreshold * 0.45f) {
          headTurnState = 0
          null
        } else if (headTurnState == 0 && yaw > yawThreshold) {
          headTurnState = 1
          GestureType.HEAD_TURN_RIGHT
        } else if (headTurnState == 0 && yaw < -yawThreshold) {
          headTurnState = -1
          GestureType.HEAD_TURN_LEFT
        } else {
          null
        }
      }
    if (turnGesture != null) {
      tryEmitGesture(
        RawGestureDetection(
          gesture = turnGesture,
          source = DetectionSource.FACE_HEAD,
          confidence = 0.90f,
        ),
        settings,
        nowMs,
      )
    }

    if (leftEye != null && rightEye != null) {
      val isWinking =
        (leftEye < 0.24f && rightEye > 0.62f) || (rightEye < 0.24f && leftEye > 0.62f)
      val fireWink =
        synchronized(stateLock) {
          if (isWinking) {
            if (winkStartMs == 0L) winkStartMs = nowMs
            if (!winkFired && nowMs - winkStartMs >= 260L) {
              winkFired = true
              true
            } else {
              false
            }
          } else {
            winkStartMs = 0L
            winkFired = false
            false
          }
        }
      if (fireWink) {
        tryEmitGesture(
          RawGestureDetection(
            gesture = GestureType.BLINK_WINK,
            source = DetectionSource.FACE_HEAD,
            confidence = 0.89f,
          ),
          settings,
          nowMs,
        )
      }
    }
  }

  private fun tryEmitGesture(
    detection: RawGestureDetection,
    settings: CalibrationSettings,
    nowMs: Long,
  ): Boolean {
    val resolvedAction = actionForGestureProvider(detection.gesture)
    val isPauseToggle = resolvedAction == DeviceAction.TOGGLE_DETECTOR_PAUSE

    if (isUserSoftPaused && !isPauseToggle) {
      return false
    }

    var shouldInvokeGesture = false
    var shouldInvokeWakeUnlock = false

    synchronized(stateLock) {
      val canUnlockWakeWithPalm =
        settings.wakeGestureGuardEnabled &&
          !isUserSoftPaused &&
          detection.gesture == GestureType.PALM_HOLD &&
          nowMs >= wakeUnlockedUntilMs
      if (resolvedAction == DeviceAction.NONE && !canUnlockWakeWithPalm) {
        return false
      }

      val cooldownFloor = if (isPauseToggle) max(settings.cooldownMs, 1400) else settings.cooldownMs
      val globalElapsed = nowMs - lastTriggerAtMs
      if (globalElapsed < cooldownFloor) {
        return false
      }

      val lastForGesture = perGestureLastTriggerMs[detection.gesture] ?: (Long.MIN_VALUE / 4)
      if (nowMs - lastForGesture < cooldownFloor) {
        return false
      }

      if (settings.wakeGestureGuardEnabled && !isUserSoftPaused) {
        val isUnlocked = nowMs < wakeUnlockedUntilMs
        if (!isUnlocked) {
          if (detection.gesture == GestureType.PALM_HOLD) {
            lastTriggerAtMs = nowMs
            perGestureLastTriggerMs[detection.gesture] = nowMs
            wakeUnlockedUntilMs = nowMs + WAKE_WINDOW_DURATION_MS
            lastDetectedGesture = GestureType.PALM_HOLD
            lastCustomName = null
            lastDetectedTimestamp = System.currentTimeMillis()
            lastDetectedElapsedMs = nowMs
            shouldInvokeWakeUnlock = true
          } else if (isPauseToggle) {
            shouldInvokeGesture = true
          }
        } else {
          wakeUnlockedUntilMs = nowMs + WAKE_WINDOW_DURATION_MS
          shouldInvokeGesture = true
        }
      } else {
        shouldInvokeGesture = true
      }

      if (shouldInvokeGesture) {
        lastTriggerAtMs = nowMs
        perGestureLastTriggerMs[detection.gesture] = nowMs
        lastDetectedGesture = detection.gesture
        lastCustomName = null
        lastDetectedTimestamp = System.currentTimeMillis()
        lastDetectedElapsedMs = nowMs
      }
    }

    if (shouldInvokeWakeUnlock) {
      onWakeUnlocked()
      return true
    }
    if (shouldInvokeGesture) {
      onGestureDetected(detection)
      return true
    }
    return false
  }

  private fun clearDtwTrailLocked() {
    dtwSampleBuffer.clear()
    dtwSampleTimestampsMs.clear()
  }

  private fun appendDtwSampleLocked(sample: SpatioTemporalSample, nowMs: Long) {
    dtwSampleBuffer.add(sample)
    dtwSampleTimestampsMs.add(nowMs)
    if (dtwSampleBuffer.size > 48) {
      dtwSampleBuffer.removeAt(0)
      if (dtwSampleTimestampsMs.isNotEmpty()) {
        dtwSampleTimestampsMs.removeAt(0)
      }
    }
  }

  private fun pruneExpiredDtwSamplesLocked(nowMs: Long) {
    while (
      dtwSampleTimestampsMs.isNotEmpty() &&
        nowMs - dtwSampleTimestampsMs[0] > DTW_MAX_TRAIL_AGE_MS
    ) {
      dtwSampleTimestampsMs.removeAt(0)
      if (dtwSampleBuffer.isNotEmpty()) {
        dtwSampleBuffer.removeAt(0)
      }
    }
  }

  private fun isCustomDtwCandidateLocked(templates: List<CustomGestureTemplate>): Boolean {
    if (isCurvedCustomShape(dtwSampleBuffer.map { NormalizedPoint(it.x, it.y) })) return true
    return templates.any { it.spatioTemporalSamples.isNotEmpty() } &&
      DtwGestureEngine.hasArticulationSignal(dtwSampleBuffer, DTW_MIN_SAMPLES)
  }

  private fun isCurvedCustomShape(points: List<NormalizedPoint>): Boolean =
    DtwGestureEngine.isCurvedCustomShape(points, minPoints = DTW_MIN_SAMPLES)

  private fun isOppositeGesture(a: GestureType, b: GestureType?): Boolean =
    when (a) {
      GestureType.SWIPE_LEFT -> b == GestureType.SWIPE_RIGHT
      GestureType.SWIPE_RIGHT -> b == GestureType.SWIPE_LEFT
      GestureType.SWIPE_UP -> b == GestureType.SWIPE_DOWN
      GestureType.SWIPE_DOWN -> b == GestureType.SWIPE_UP
      else -> false
    }

  private fun isWakeLocked(settings: CalibrationSettings, nowMs: Long): Boolean =
    settings.wakeGestureGuardEnabled && nowMs >= wakeUnlockedUntilMs

  private fun refreshWakeWindowLocked(settings: CalibrationSettings, nowMs: Long) {
    if (settings.wakeGestureGuardEnabled) {
      wakeUnlockedUntilMs = nowMs + WAKE_WINDOW_DURATION_MS
    }
  }

  fun recordCommittedFrame(nowMs: Long) {
    synchronized(stateLock) {
      lastAnalyzedAtMs = nowMs
      fpsFrameCount++
      if (nowMs - fpsWindowStartMs >= 1000L) {
        currentFps = fpsFrameCount
        fpsFrameCount = 0
        fpsWindowStartMs = nowMs
      }
    }
  }

  fun buildTelemetrySnapshot(
    optDx: Float,
    optDy: Float,
    optEnergy: Float,
    proximityRatio: Float,
    exposureEv: Int,
    isLowLightBoostActive: Boolean,
    thermalThrottled: Boolean,
    settings: CalibrationSettings,
    nowMs: Long,
  ): DetectorTelemetry {
    synchronized(stateLock) {
      val wakeRemaining =
        if (settings.wakeGestureGuardEnabled) {
          max(0L, wakeUnlockedUntilMs - nowMs)
        } else {
          0L
        }
      val wakeLocked = settings.wakeGestureGuardEnabled && wakeRemaining <= 0L
      val snapshotPointer = if (wakeLocked || isUserSoftPaused) null else latestPointerPos
      val snapshotDragging = isPointerDragging
      val snapshotPinching = isPinchClosedVisual
      val snapshotAnalogLevel = latestAnalogLevel
      val snapshotAnalogEngaged = latestAnalogEngaged
      val snapshotTrail =
        if (isRecordingTrail) recordingSampleBuffer.map { NormalizedPoint(it.x, it.y) }
        else dtwSampleBuffer.map { NormalizedPoint(it.x, it.y) }
      val snapshotStage = if (isUserSoftPaused) PipelineStage.SLEEP_USER_PAUSED else currentStage

      return DetectorTelemetry(
        fps = currentFps,
        handPoints = latestHandPoints,
        secondaryHandPoints = latestSecondaryHandPoints,
        handConnections = latestHandConnections,
        handPoints3dCount = if (latestIsMediaPipeActive && latestHandPoints.size == 21) 21 else 0,
        handsDetectedCount = latestHandsDetectedCount,
        primaryHandSide = latestPrimaryHandSide,
        isMediaPipeActive = latestIsMediaPipeActive,
        predictedRoi = latestPredictedRoi,
        yuvForegroundCentroid = latestYuvCentroid,
        yuvForegroundRatio = latestYuvFgRatio,
        activeStaticHandPose = latestStaticPoseLabel,
        temporalSequenceLabel = latestTemporalLabel,
        fingerCount = latestFingerCount,
        wristAngleDeg = latestWristAngleDeg,
        handDepthZ = latestHandDepthZ,
        faceCenter = latestFaceCenter,
        faceYaw = latestFaceYaw,
        facePitch = latestFacePitch,
        faceRoll = latestFaceRoll,
        leftEyeOpen = latestLeftEye,
        rightEyeOpen = latestRightEye,
        opticalMotionDx = optDx,
        opticalMotionDy = optDy,
        opticalEnergy = optEnergy,
        proximityRatio = proximityRatio,
        holdProgress = latestHoldProgress,
        pinchRatio = latestPinchRatio,
        pinchDistanceCm = latestPinchDistanceCm,
        peakVelocity = latestPeakVelocity,
        meanLuma = latestMeanLuma,
        exposureEv = exposureEv,
        isLowLightBoostActive = isLowLightBoostActive,
        pipelineStage = snapshotStage,
        egoMotionSuppressed = latestEgoSuppressed,
        thermalThrottled = thermalThrottled,
        isWakeLocked = wakeLocked,
        wakeWindowRemainingMs = wakeRemaining,
        isUserSoftPaused = isUserSoftPaused,
        analogLevel = snapshotAnalogLevel,
        isAnalogEngaged = snapshotAnalogEngaged,
        pointerPosition = snapshotPointer,
        isPointerDragging = snapshotDragging || snapshotPinching,
        activeTrail = snapshotTrail,
        lastDetectedGesture = lastDetectedGesture,
        lastCustomGestureName = lastCustomName,
        lastDetectionTimestamp = lastDetectedTimestamp,
        lastDetectionElapsedMs = lastDetectedElapsedMs,
        frameWidth = latestFrameWidth,
        frameHeight = latestFrameHeight,
      )
    }
  }
}
