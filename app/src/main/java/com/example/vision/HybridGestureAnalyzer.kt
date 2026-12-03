package com.example.vision

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import androidx.annotation.OptIn
import androidx.annotation.VisibleForTesting
import androidx.camera.core.ExperimentalGetImage
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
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
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetectorOptions
import com.google.mlkit.vision.pose.Pose
import com.google.mlkit.vision.pose.PoseDetection
import com.google.mlkit.vision.pose.PoseLandmark
import com.google.mlkit.vision.pose.defaults.PoseDetectorOptions
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledExecutorService
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

data class RawGestureDetection(
  val gesture: GestureType,
  val source: DetectionSource,
  val confidence: Float,
)

class HybridGestureAnalyzer(
  context: Context,
  private val sensorFusion: SensorFusionMonitor,
  private val lowLightController: LowLightController,
  private val settingsProvider: () -> CalibrationSettings,
  private val customTemplatesProvider: () -> List<CustomGestureTemplate>,
  private val actionForGestureProvider: (GestureType) -> DeviceAction = { DeviceAction.NONE },
  private val onTelemetry: (DetectorTelemetry) -> Unit,
  private val onGestureDetected: (RawGestureDetection) -> Unit,
  private val onCustomGestureDetected: (CustomGestureTemplate, Float) -> Unit,
  private val onAnalogLevelChanged: (AnalogControlMode, Float) -> Unit,
  private val onPointerPositionUpdated: (NormalizedPoint?, PointerMode, Boolean, Boolean) -> Unit =
    { _, _, _, _ -> },
  private val onPointerTap: (NormalizedPoint, PointerMode) -> Unit,
  private val onPointerDragStart: (NormalizedPoint, PointerMode) -> Unit = { _, _ -> },
  private val onPointerDragMove: (NormalizedPoint, PointerMode) -> Unit = { _, _ -> },
  private val onPointerDragEnd: (NormalizedPoint, PointerMode) -> Unit = { _, _ -> },
  private val onLuminanceSampled: (Float) -> Unit,
  private val onRecordingPointsUpdated: (List<NormalizedPoint>, List<SpatioTemporalSample>) -> Unit,
  private val onWakeUnlocked: () -> Unit = {},
  initialSoftPaused: Boolean = false,
  initialRecording: Boolean = false,
  private val onSoftPauseChanged: (Boolean) -> Unit = {},
  private val onAnalogDisengaged: () -> Unit = {},
) : ImageAnalysis.Analyzer {

  companion object {
    private const val PIPELINE_STALL_TIMEOUT_MS = 1200L
    private const val HARD_PIPELINE_ABANDON_MS = 4500L
    private const val MAX_IN_FLIGHT_FRAMES = 3

    private val teardownExecutor: ScheduledExecutorService =
      Executors.newScheduledThreadPool(2) { r ->
        Thread(r, "GestoCam-Teardown").apply { isDaemon = true }
      }

    fun normalizeAnalogVerticalLevel(y: Float, minY: Float, maxY: Float): Float =
      HandInteractionProcessor.normalizeAnalogVerticalLevel(y, minY, maxY)
  }

  private val appContext = context.applicationContext

  private val mediaPipeEngine = MediaPipeHandEngine()
  private val yuvSegmenter = YuvHandSegmenter()
  private val kalmanTracker = KalmanRoiTracker()
  private val uprightExtractor = PooledUprightExtractor()

  private val processor =
    HandInteractionProcessor(
      actionForGestureProvider = actionForGestureProvider,
      customTemplatesProvider = customTemplatesProvider,
      onGestureDetected = onGestureDetected,
      onCustomGestureDetected = onCustomGestureDetected,
      onAnalogLevelChanged = onAnalogLevelChanged,
      onPointerPositionUpdated = onPointerPositionUpdated,
      onPointerTap = onPointerTap,
      onPointerDragStart = onPointerDragStart,
      onPointerDragMove = onPointerDragMove,
      onPointerDragEnd = onPointerDragEnd,
      onRecordingPointsUpdated = onRecordingPointsUpdated,
      onWakeUnlocked = onWakeUnlocked,
      initialSoftPaused = initialSoftPaused,
      initialRecording = initialRecording,
      onSoftPauseChanged = onSoftPauseChanged,
      onAnalogDisengaged = onAnalogDisengaged,
    )

  private val poseDetectorDelegate = lazy {
    PoseDetection.getClient(
      PoseDetectorOptions.Builder().setDetectorMode(PoseDetectorOptions.STREAM_MODE).build()
    )
  }
  private val poseDetector by poseDetectorDelegate

  private val faceDetectorDelegate = lazy {
    FaceDetection.getClient(
      FaceDetectorOptions.Builder()
        .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
        .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_ALL)
        .build()
    )
  }
  private val faceDetector by faceDetectorDelegate

  private class ActiveFrameLease(val startedAtMs: Long, val abandonOnce: () -> Unit)

  private val lifecycleLock = Any()
  private val kalmanLock = Any()
  private val mlKitCallbackExecutor: ExecutorService =
    Executors.newSingleThreadExecutor { r ->
      Thread(r, "GestoCam-MLKit-CB").apply { isDaemon = true }
    }
  private val activeFrameToken = AtomicLong(0L)
  private val frameSequence = AtomicLong(0L)
  @Volatile private var activeFrameStartedAtMs = 0L
  private val inFlightFramesCount = AtomicInteger(0)
  private val pendingMlKitTasks = AtomicInteger(0)
  private val activeFrameLeases = ConcurrentHashMap<Long, ActiveFrameLease>()
  @Volatile private var isClosed = false
  private val mediaPipeDisposed = AtomicBoolean(false)
  private val detectorsDisposed = AtomicBoolean(false)
  private val detectorsClosed = AtomicBoolean(false)
  @Volatile private var lastRoiMissed = false
  private val poseKinematicsLock = Any()
  private var lastPoseSmoothX = 0f
  private var lastPoseSmoothY = 0f
  private var lastPoseSampleMs = 0L

  fun setUserSoftPaused(paused: Boolean) {
    val settings = settingsProvider()
    val nowMs = SystemClock.elapsedRealtime()
    processor.setUserSoftPaused(paused, settings, nowMs)
    if (!isClosed) {
      emitTelemetry(0f, 0f, 0f, 0f, settings, nowMs)
    }
  }

  fun toggleUserSoftPause(): Boolean {
    val settings = settingsProvider()
    val nowMs = SystemClock.elapsedRealtime()
    val next = processor.toggleUserSoftPause(settings, nowMs)
    if (!isClosed) {
      emitTelemetry(0f, 0f, 0f, 0f, settings, nowMs)
    }
    return next
  }

  fun isSoftPaused(): Boolean = processor.isUserSoftPaused

  fun endActivePointerDrag() {
    val modeSnapshot = settingsProvider().pointerMode
    processor.endActivePointerDrag(modeSnapshot, notifyPointerHidden = !isClosed)
  }

  fun cancelActivePointerDrag() {
    val modeSnapshot = settingsProvider().pointerMode
    processor.cancelActivePointerDrag(modeSnapshot, isClosed = isClosed)
  }

  fun setRecordingMode(recording: Boolean) {
    processor.setRecordingMode(recording)
  }

  fun getRecordedTrajectory(): Pair<List<NormalizedPoint>, List<SpatioTemporalSample>> =
    processor.getRecordedTrajectory()

  fun resetTransientStateOnStop() {
    yuvSegmenter.reset()
    synchronized(kalmanLock) {
      lastRoiMissed = true
      kalmanTracker.onHandMissed()
    }
    processor.resetTransientTrackingOnStop(settingsProvider(), SystemClock.elapsedRealtime())
  }

  @OptIn(ExperimentalGetImage::class)
  override fun analyze(imageProxy: ImageProxy) {
    try {
      analyzeInternal(imageProxy)
    } finally {
      runCatching { imageProxy.close() }
    }
  }

  private fun analyzeInternal(imageProxy: ImageProxy) {
    if (isClosed) return

    val nowMs = SystemClock.elapsedRealtime()
    val settings = settingsProvider()

    if (!sensorFusion.isScreenInteractive()) {
      val shouldUpdate =
        processor.enterScreenSleepIfNeeded(
          settings = settings,
          nowMs = nowMs,
          watchdogIntervalMs = HandInteractionProcessor.WATCHDOG_INTERVAL_MS,
        )
      if (shouldUpdate) {
        emitTelemetry(0f, 0f, 0f, 0f, settings, nowMs)
      }
      return
    }

    reclaimExpiredLeases(nowMs)

    val existingToken = activeFrameToken.get()
    if (existingToken != 0L && nowMs - activeFrameStartedAtMs > PIPELINE_STALL_TIMEOUT_MS) {
      activeFrameToken.compareAndSet(existingToken, 0L)
    }

    val thermalFloor = if (sensorFusion.isThermalThrottled) 105L else 0L
    val targetIntervalMs =
      when {
        processor.isRecordingTrail -> min(settings.fpsMode.intervalMs, 50L)
        processor.isUserSoftPaused -> max(HandInteractionProcessor.WATCHDOG_INTERVAL_MS, thermalFloor)
        settings.adaptivePowerWatchdog &&
          processor.currentStage == PipelineStage.STANDBY_WATCHDOG ->
          max(HandInteractionProcessor.WATCHDOG_INTERVAL_MS, thermalFloor)
        else -> max(settings.fpsMode.intervalMs, thermalFloor)
      }

    if (nowMs - processor.lastAnalyzedTimeMs() < targetIntervalMs) {
      return
    }

    val mayDispatchNeural =
      processor.currentStage != PipelineStage.STANDBY_WATCHDOG &&
        (settings.enableMediaPipeEngine ||
          settings.enablePoseEngine ||
          settings.enableFaceEngine ||
          processor.isRecordingTrail)
    if (
      inFlightFramesCount.get() >= MAX_IN_FLIGHT_FRAMES ||
        (mayDispatchNeural && activeFrameToken.get() != 0L)
    ) {
      return
    }

    val egoSuppressed =
      settings.imuCompensationEnabled &&
        sensorFusion.gyroAngularSpeedRadSec > 0.85f
    val rotation = imageProxy.imageInfo.rotationDegrees
    val rotW = if (rotation == 90 || rotation == 270) imageProxy.height else imageProxy.width
    val rotH = if (rotation == 90 || rotation == 270) imageProxy.width else imageProxy.height
    processor.updateFrameMetrics(rotW, rotH, egoSuppressed)

    // 1. Chromatic Skin Mask + Adaptive Background Subtraction (RGBA_8888 & YUV_420_888)
    val yuvResult =
      if (
        settings.enableYuvSegmentation ||
          settings.enableOpticalEngine ||
          settings.adaptivePowerWatchdog ||
          settings.adaptiveLowLightEnabled
      ) {
        yuvSegmenter.analyzeImageProxy(
          imageProxy = imageProxy,
          rotationDegrees = rotation,
          mirrorHorizontal = settings.mirrorHorizontal,
          sensitivity = settings.sensitivity,
          enableSkinMask = settings.enableYuvSegmentation,
          hardwareProximityNear = sensorFusion.isNearProximityHardware,
          nowMs = nowMs,
        )
      } else {
        null
      }

    val meanLuma = yuvResult?.meanLuma ?: processor.getMeanLumaSnapshot()
    processor.updateYuvMetrics(meanLuma, yuvResult?.foregroundCentroid, yuvResult?.foregroundRatio ?: 0f)
    onLuminanceSampled(meanLuma)

    val mpLoaded =
      if (settings.enableMediaPipeEngine) {
        if (mediaPipeEngine.isReady()) {
          true
        } else {
          mediaPipeEngine.triggerAsyncPreload(appContext)
          false
        }
      } else {
        false
      }
    processor.setMediaPipeActive(mpLoaded)

    val proximityRatio =
      processor.evaluateOpticalCover(
        yuvResult = yuvResult,
        hardwareProximityNear = sensorFusion.isNearProximityHardware,
        settings = settings,
        nowMs = nowMs,
      )

    val optDx = yuvResult?.motionDx ?: 0f
    val optDy = yuvResult?.motionDy ?: 0f
    val optEnergy = yuvResult?.motionEnergy ?: 0f

    val hasMotionSignal =
      processor.isRecordingTrail ||
        processor.isDraggingNow() ||
        optEnergy > 0.14f ||
        (yuvResult?.foregroundRatio ?: 0f) > 0.03f ||
        proximityRatio > 0.1f ||
        sensorFusion.isNearProximityHardware
    processor.updateStageAndPresence(hasMotionSignal, settings, nowMs)

    val willRunNeuralHandThisFrame =
      !processor.isUserSoftPaused &&
        processor.currentStage != PipelineStage.STANDBY_WATCHDOG &&
        (mpLoaded || settings.enablePoseEngine)
    if (!willRunNeuralHandThisFrame) {
      processor.maybeEmitOpticalWaveFallback(
        yuvResult = yuvResult,
        egoSuppressed = egoSuppressed,
        settings = settings,
        nowMs = nowMs,
        onClearOpticalTrail = { yuvSegmenter.clearMotionTrail() },
      )
    }

    val acquiredInFlight =
      synchronized(lifecycleLock) {
        if (isClosed) {
          false
        } else {
          inFlightFramesCount.incrementAndGet()
          true
        }
      }
    if (!acquiredInFlight) return

    val inFlightReleased = AtomicBoolean(false)
    val mainUprightRefReleased = AtomicBoolean(false)
    fun releaseInFlightFrame() {
      if (!inFlightReleased.compareAndSet(false, true)) return
      val shouldDispose =
        synchronized(lifecycleLock) {
          inFlightFramesCount.decrementAndGet() == 0 && isClosed
        }
      if (shouldDispose) {
        disposeDetectorsIfClosed()
      }
    }

    var uprightBitmap: Bitmap? = null
    var roiPair: Pair<Bitmap, NormalizedRect>? = null
    val uprightRefs = AtomicInteger(1)
    var frameToken = 0L
    var asyncPipelineArmed = false

    fun releaseUprightRef() {
      if (uprightRefs.decrementAndGet() == 0) {
        uprightExtractor.releaseUprightBitmap(uprightBitmap)
      }
    }

    fun releaseMainUprightRef() {
      if (mainUprightRefReleased.compareAndSet(false, true)) {
        releaseUprightRef()
      }
    }

    try {

      val shouldRunNeural =
        (processor.isUserSoftPaused || processor.currentStage != PipelineStage.STANDBY_WATCHDOG) &&
          (mpLoaded || settings.enablePoseEngine || settings.enableFaceEngine || processor.isRecordingTrail)

      frameToken = frameSequence.incrementAndGet()
      if (!shouldRunNeural) {
        processor.recordCommittedFrame(nowMs)
        processor.clearPointerUiOnNoNeural(settings, isClosed)
        if (!isClosed) {
          emitTelemetry(optDx, optDy, optEnergy, proximityRatio, settings, nowMs)
        }
        return
      }
      if (isClosed || !activeFrameToken.compareAndSet(0L, frameToken)) {
        return
      }
      activeFrameStartedAtMs = nowMs
      activeFrameLeases[frameToken] =
        ActiveFrameLease(startedAtMs = nowMs) {
          releaseMainUprightRef()
          releaseInFlightFrame()
        }
      processor.recordCommittedFrame(nowMs)

      // 2. Lease-pooled Upright Bitmap & immediate ImageProxy close
      val mirrorAtExtract = settings.mirrorHorizontal
      uprightBitmap =
        uprightExtractor.acquireUprightBitmap(
          imageProxy = imageProxy,
          rotationDegrees = rotation,
          mirrorHorizontal = mirrorAtExtract,
        )
      runCatching { imageProxy.close() }

      val localUpright = uprightBitmap
      if (localUpright == null || isClosed) {
        activeFrameLeases.remove(frameToken)
        activeFrameToken.compareAndSet(frameToken, 0L)
        if (!isClosed) {
          emitTelemetry(optDx, optDy, optEnergy, proximityRatio, settings, nowMs)
        }
        return
      }

      val bitmapInputLazy =
        lazy(LazyThreadSafetyMode.SYNCHRONIZED) { InputImage.fromBitmap(localUpright, 0) }
      val bmpW = localUpright.width.toFloat()
      val bmpH = localUpright.height.toFloat()
      processor.updateFrameMetrics(localUpright.width, localUpright.height, egoSuppressed)

      val hasFacePauseToggle =
        actionForGestureProvider(GestureType.BLINK_WINK) == DeviceAction.TOGGLE_DETECTOR_PAUSE ||
          actionForGestureProvider(GestureType.HEAD_TURN_LEFT) == DeviceAction.TOGGLE_DETECTOR_PAUSE ||
          actionForGestureProvider(GestureType.HEAD_TURN_RIGHT) == DeviceAction.TOGGLE_DETECTOR_PAUSE

      val runFace =
        if (processor.isUserSoftPaused) {
          settings.enableFaceEngine && hasFacePauseToggle
        } else {
          settings.enableFaceEngine ||
            settings.pointerMode == PointerMode.HEAD_POINTER ||
            settings.pointerMode == PointerMode.HEAD_HAND_FUSION
        }

      val runPoseWhenMpMisses =
        if (processor.isUserSoftPaused) {
          !mpLoaded &&
            (settings.enablePoseEngine ||
              actionForGestureProvider(GestureType.PALM_HOLD) == DeviceAction.TOGGLE_DETECTOR_PAUSE)
        } else {
          settings.enablePoseEngine || (processor.isRecordingTrail && !mpLoaded)
        }

      // Predict Kalman ROI only when MediaPipe is loaded and didn't just miss (avoid phantom HUD ROI projection).
      val (roiMissedSnapshot, predictedRoi) =
        synchronized(kalmanLock) {
          val missed = lastRoiMissed
          val roi =
            if (mpLoaded && settings.enableKalmanRoi && !missed) {
              kalmanTracker.predictNextRoi(nowMs)
            } else {
              null
            }
          missed to roi
        }

      if (mpLoaded) {
        processor.updatePredictedRoi(predictedRoi)
      } else {
        processor.clearMediaPipeMissTelemetry()
        mediaPipeEngine.resetTransientStates()
      }

      val allowZoomedRoiForFrame =
        !settings.enableBimanualGestures ||
          (processor.getHandsDetectedCountSnapshot() <= 1 && frameToken % 8L != 0L)
      roiPair =
        if (
          mpLoaded &&
            settings.enableKalmanRoi &&
            allowZoomedRoiForFrame &&
            !roiMissedSnapshot &&
            predictedRoi != null
        ) {
          uprightExtractor.acquireZoomedRoiBitmap(localUpright, predictedRoi)
        } else {
          null
        }
      val mpBitmap = roiPair?.first ?: localUpright
      val activeRoi = roiPair?.second

      val pendingCount = AtomicInteger(1 + (if (runFace) 1 else 0))

      fun finishStep() {
        if (pendingCount.decrementAndGet() == 0) {
          try {
            activeFrameLeases.remove(frameToken)
            val isOwnerFrame = activeFrameToken.compareAndSet(frameToken, 0L)
            if (isOwnerFrame && !isClosed) {
              val currentSettings = settingsProvider()
              val finishMs = SystemClock.elapsedRealtime()
              if (willRunNeuralHandThisFrame && processor.hasNoHandPoints()) {
                processor.maybeEmitOpticalWaveFallback(
                  yuvResult = yuvResult,
                  egoSuppressed = egoSuppressed,
                  settings = currentSettings,
                  nowMs = finishMs,
                  onClearOpticalTrail = { yuvSegmenter.clearMotionTrail() },
                )
              }
              if (processor.hasActiveHandOrFace()) {
                processor.markPresenceActive(finishMs)
              }
              processor.dispatchPointerSnapshotIfVisible(currentSettings, finishMs)
              emitTelemetry(optDx, optDy, optEnergy, proximityRatio, currentSettings, finishMs)
            }
          } finally {
            activeFrameLeases.remove(frameToken)
            activeFrameToken.compareAndSet(frameToken, 0L)
            releaseMainUprightRef()
            releaseInFlightFrame()
          }
        }
      }

      fun trySchedulePoseFallback(onSkippedOrFailed: () -> Unit) {
        val scheduled =
          synchronized(lifecycleLock) {
            if (isClosed) {
              false
            } else {
              // Acquire ref BEFORE async task so HARD_PIPELINE_ABANDON_MS cannot recycle localUpright while Pose reads it.
              uprightRefs.incrementAndGet()
              pendingMlKitTasks.incrementAndGet()
              val poseRefReleased = AtomicBoolean(false)
              fun releasePoseRefOnce() {
                if (poseRefReleased.compareAndSet(false, true)) {
                  releaseUprightRef()
                }
              }
              try {
                val input = bitmapInputLazy.value
                poseDetector
                  .process(input)
                  .addOnCompleteListener(mlKitCallbackExecutor) { poseTask ->
                    try {
                      if (poseTask.isSuccessful && !isClosed && activeFrameToken.get() == frameToken) {
                        val s2 = settingsProvider()
                        processPoseResult(
                          pose = poseTask.result,
                          width = bmpW,
                          height = bmpH,
                          preMirrored = mirrorAtExtract,
                          settings = s2,
                          nowMs = SystemClock.elapsedRealtime(),
                        )
                      }
                    } finally {
                      releasePoseRefOnce()
                      finishStep()
                      releaseMlKitTaskAndMaybeShutdownExecutor()
                    }
                  }
                true
              } catch (_: Throwable) {
                releasePoseRefOnce()
                releaseMlKitTaskAndMaybeShutdownExecutor()
                false
              }
            }
          }
        if (!scheduled) {
          onSkippedOrFailed()
        }
      }

      asyncPipelineArmed = true

      if (runFace) {
        val faceScheduled =
          synchronized(lifecycleLock) {
            if (isClosed) {
              false
            } else {
              // Acquire ref BEFORE async task so HARD_PIPELINE_ABANDON_MS cannot recycle localUpright while Face reads it.
              uprightRefs.incrementAndGet()
              pendingMlKitTasks.incrementAndGet()
              val faceRefReleased = AtomicBoolean(false)
              fun releaseFaceRefOnce() {
                if (faceRefReleased.compareAndSet(false, true)) {
                  releaseUprightRef()
                }
              }
              try {
                val input = bitmapInputLazy.value
                faceDetector
                  .process(input)
                  .addOnCompleteListener(mlKitCallbackExecutor) { task ->
                    try {
                      if (task.isSuccessful && !isClosed && activeFrameToken.get() == frameToken) {
                        val curSettings = settingsProvider()
                        processFaceResult(
                          faces = task.result,
                          width = bmpW,
                          height = bmpH,
                          preMirrored = mirrorAtExtract,
                          settings = curSettings,
                          nowMs = SystemClock.elapsedRealtime(),
                        )
                      }
                    } finally {
                      releaseFaceRefOnce()
                      finishStep()
                      releaseMlKitTaskAndMaybeShutdownExecutor()
                    }
                  }
                true
              } catch (_: Throwable) {
                releaseFaceRefOnce()
                releaseMlKitTaskAndMaybeShutdownExecutor()
                false
              }
            }
          }
        if (!faceScheduled) {
          finishStep()
        }
      }

      var primaryStepDispatched = false
      try {
        val localRoiPair = roiPair
        val submittedMp =
          if (mpLoaded && !isClosed) {
            if (localRoiPair == null) {
              uprightRefs.incrementAndGet()
            }
            val mpImageRelease: () -> Unit =
              if (localRoiPair != null) {
                { uprightExtractor.releaseRoiBitmap(localRoiPair.first) }
              } else {
                { releaseUprightRef() }
              }
            val accepted =
              mediaPipeEngine.detectAsync(
                uprightBitmap = mpBitmap,
                nowMs = nowMs,
                enableBimanual = settings.enableBimanualGestures,
                mirrorHorizontal = mirrorAtExtract,
                activeRoi = activeRoi,
                contextForReinit = appContext,
                onImageReleased = mpImageRelease,
              ) { mpOutput ->
                var delegatedToPose = false
                try {
                  if (isClosed || activeFrameToken.get() != frameToken) {
                    return@detectAsync
                  }
                  val curSettings = settingsProvider()
                  val cbMs = SystemClock.elapsedRealtime()
                  if (mpOutput != null) {
                    processor.markPresenceActive(cbMs)
                    synchronized(kalmanLock) {
                      lastRoiMissed = false
                      if (curSettings.enableKalmanRoi) {
                        kalmanTracker.observeHandBounds(mpOutput.analysis.bounds, cbMs, isHighConfidence = true)
                      }
                    }
                    if (curSettings.enableKalmanRoi) {
                      processor.updatePredictedRoi(mpOutput.analysis.bounds)
                    }
                    handleMediaPipeHandOutput(mpOutput, curSettings, cbMs)
                  } else {
                    synchronized(kalmanLock) {
                      lastRoiMissed = true
                      if (curSettings.enableKalmanRoi) {
                        kalmanTracker.onHandMissed()
                      }
                    }
                    processor.onMediaPipeTransientMiss()

                    if (runPoseWhenMpMisses && !isClosed) {
                      delegatedToPose = true
                      trySchedulePoseFallback { finishStep() }
                    } else {
                      processor.resetHandTrackingOutputs(curSettings, cbMs)
                    }
                  }
                } finally {
                  if (!delegatedToPose) {
                    finishStep()
                  }
                }
              }
            if (!accepted) {
              mpImageRelease()
            } else {
              primaryStepDispatched = true
            }
            accepted
          } else {
            uprightExtractor.releaseRoiBitmap(localRoiPair?.first)
            false
          }

        if (!submittedMp) {
          if (runPoseWhenMpMisses && !isClosed) {
            primaryStepDispatched = true
            trySchedulePoseFallback { finishStep() }
          } else {
            if (!isClosed && activeFrameToken.get() == frameToken) {
              if (settings.enableKalmanRoi) {
                synchronized(kalmanLock) { kalmanTracker.onHandMissed() }
              }
              processor.updatePredictedRoi(null)
              processor.resetHandTrackingOutputs(settings, nowMs)
            }
            primaryStepDispatched = true
            finishStep()
          }
        }
      } catch (t: Throwable) {
        if (!primaryStepDispatched) {
          roiPair?.first?.let { uprightExtractor.releaseRoiBitmap(it) }
          finishStep()
        }
        throw t
      }
    } finally {
      if (!asyncPipelineArmed) {
        if (frameToken != 0L) {
          activeFrameLeases.remove(frameToken)
          activeFrameToken.compareAndSet(frameToken, 0L)
        }
        roiPair?.first?.let { uprightExtractor.releaseRoiBitmap(it) }
        if (uprightBitmap != null) {
          releaseMainUprightRef()
        }
        releaseInFlightFrame()
      }
    }
  }

  private fun reclaimExpiredLeases(nowMs: Long) {
    val leaseIter = activeFrameLeases.entries.iterator()
    while (leaseIter.hasNext()) {
      val entry = leaseIter.next()
      if (nowMs - entry.value.startedAtMs > HARD_PIPELINE_ABANDON_MS) {
        if (activeFrameLeases.remove(entry.key, entry.value)) {
          activeFrameToken.compareAndSet(entry.key, 0L)
          entry.value.abandonOnce()
        }
      }
    }
  }

  private fun forceAbandonAllLeasesOnTeardown() {
    val leaseIter = activeFrameLeases.entries.iterator()
    while (leaseIter.hasNext()) {
      val entry = leaseIter.next()
      if (activeFrameLeases.remove(entry.key, entry.value)) {
        activeFrameToken.compareAndSet(entry.key, 0L)
        entry.value.abandonOnce()
      }
    }
  }

  @VisibleForTesting
  internal fun handleMediaPipeOutputForTest(
    output: MediaPipeFrameOutput,
    settings: CalibrationSettings,
    nowMs: Long,
  ) {
    handleMediaPipeHandOutput(output, settings, nowMs)
  }

  private fun handleMediaPipeHandOutput(
    output: MediaPipeFrameOutput,
    settings: CalibrationSettings,
    nowMs: Long,
  ) {
    val analysis = output.analysis
    val smoothX = analysis.primaryIndexTip.x
    val smoothY = analysis.primaryIndexTip.y
    val (vx, vy) = synchronized(kalmanLock) { kalmanTracker.currentVelocity() }
    val speed = hypot(vx, vy)
    processor.updateMediaPipeTelemetry(
      points21 = analysis.points21,
      secondaryPoints = output.secondaryHandPoints,
      handsCount = output.handsDetectedCount,
      handSide = output.primaryHandSide,
      connections = MediaPipeHandEngine.HAND_CONNECTIONS,
      staticPoseLabel = analysis.staticPoseLabel,
      fingerCount = analysis.fingerCount,
      wristAngleDeg = analysis.wristAngleDeg,
      avgZ = analysis.avgZ,
      pinchRatio = analysis.pinchRatio,
      pinchDistanceCm = analysis.pinchDistanceCm,
      handTipX = smoothX,
      handTipY = smoothY,
      speed = speed,
      nowMs = nowMs,
    )

    val normalizedFrame =
      NormalizedHandFrame(
        source = DetectionSource.MEDIAPIPE_21,
        smoothX = smoothX,
        smoothY = smoothY,
        avgZ = analysis.avgZ,
        palmSpan = analysis.palmSpan,
        wristAngleDeg = analysis.wristAngleDeg,
        wristAngleRad = analysis.wristAngleRad,
        fingerCount = analysis.fingerCount,
        pinchRatio = analysis.pinchRatio,
        isPinched = analysis.isPinched || analysis.pinchRatio < 0.34f,
        isOpenPinch = !analysis.isPinched && analysis.pinchRatio > 0.50f,
        pinchDistanceCm = analysis.pinchDistanceCm,
        hasPinchDistance = true,
        supportsRotaryKnob = true,
        supportsTemporalClassifier = true,
        enforcePalmHoldFingerGate = true,
        staticPose = analysis.staticPose,
        stableStaticGesture = output.stableStaticGesture,
        airPushDetected = output.airPushDetected,
        bimanualGesture = output.bimanualGesture,
        pinchConfidence = if (analysis.pinchDistanceCm != null) 0.96f else 0.94f,
        speed = speed,
      )
    processor.processHandFrame(normalizedFrame, settings, nowMs)
  }

  private fun processPoseResult(
    pose: Pose,
    width: Float,
    height: Float,
    preMirrored: Boolean,
    settings: CalibrationSettings,
    nowMs: Long,
  ) {
    fun norm(landmark: PoseLandmark?): NormalizedPoint? {
      if (landmark == null || landmark.inFrameLikelihood < 0.45f) return null
      val rawX = (landmark.position.x / width).coerceIn(0f, 1f)
      val x = if (preMirrored) rawX else if (settings.mirrorHorizontal) 1f - rawX else rawX
      val y = (landmark.position.y / height).coerceIn(0f, 1f)
      return NormalizedPoint(x, y)
    }

    val leftShoulder = norm(pose.getPoseLandmark(PoseLandmark.LEFT_SHOULDER))
    val rightShoulder = norm(pose.getPoseLandmark(PoseLandmark.RIGHT_SHOULDER))
    val shoulderYMin = listOfNotNull(leftShoulder?.y, rightShoulder?.y).minOrNull()
    processor.updateShoulderBaseline(leftShoulder, rightShoulder, shoulderYMin, nowMs)

    val landmarkIds =
      listOf(
        PoseLandmark.LEFT_SHOULDER,
        PoseLandmark.LEFT_ELBOW,
        PoseLandmark.LEFT_WRIST,
        PoseLandmark.LEFT_THUMB,
        PoseLandmark.LEFT_INDEX,
        PoseLandmark.LEFT_PINKY,
        PoseLandmark.RIGHT_SHOULDER,
        PoseLandmark.RIGHT_ELBOW,
        PoseLandmark.RIGHT_WRIST,
        PoseLandmark.RIGHT_THUMB,
        PoseLandmark.RIGHT_INDEX,
        PoseLandmark.RIGHT_PINKY,
      )

    val points = mutableListOf<NormalizedPoint>()
    val indexByType = mutableMapOf<Int, Int>()
    for (id in landmarkIds) {
      val pt = norm(pose.getPoseLandmark(id))
      if (pt != null) {
        indexByType[id] = points.size
        points.add(pt)
      }
    }

    val connectionPairs =
      listOf(
        PoseLandmark.LEFT_SHOULDER to PoseLandmark.LEFT_ELBOW,
        PoseLandmark.LEFT_ELBOW to PoseLandmark.LEFT_WRIST,
        PoseLandmark.LEFT_WRIST to PoseLandmark.LEFT_THUMB,
        PoseLandmark.LEFT_WRIST to PoseLandmark.LEFT_INDEX,
        PoseLandmark.LEFT_WRIST to PoseLandmark.LEFT_PINKY,
        PoseLandmark.RIGHT_SHOULDER to PoseLandmark.RIGHT_ELBOW,
        PoseLandmark.RIGHT_ELBOW to PoseLandmark.RIGHT_WRIST,
        PoseLandmark.RIGHT_WRIST to PoseLandmark.RIGHT_THUMB,
        PoseLandmark.RIGHT_WRIST to PoseLandmark.RIGHT_INDEX,
        PoseLandmark.RIGHT_WRIST to PoseLandmark.RIGHT_PINKY,
      )

    val resolvedConnections =
      connectionPairs.mapNotNull { (a, b) ->
        val ia = indexByType[a]
        val ib = indexByType[b]
        if (ia != null && ib != null) ia to ib else null
      }

    processor.updatePosePointsAndConnections(points, resolvedConnections)

    val leftActive =
      pose.getPoseLandmark(PoseLandmark.LEFT_INDEX)?.takeIf { it.inFrameLikelihood >= 0.55f }
        ?: pose.getPoseLandmark(PoseLandmark.LEFT_WRIST)?.takeIf { it.inFrameLikelihood >= 0.55f }
    val rightActive =
      pose.getPoseLandmark(PoseLandmark.RIGHT_INDEX)?.takeIf { it.inFrameLikelihood >= 0.55f }
        ?: pose.getPoseLandmark(PoseLandmark.RIGHT_WRIST)?.takeIf { it.inFrameLikelihood >= 0.55f }

    val useLeft =
      when {
        leftActive != null && rightActive != null -> leftActive.position.y < rightActive.position.y
        leftActive != null -> true
        else -> false
      }
    val primaryLandmark = if (useLeft) leftActive else rightActive

    if (primaryLandmark == null) {
      if (settings.enableKalmanRoi && !processor.isMediaPipeActiveSnapshot()) {
        synchronized(kalmanLock) {
          lastRoiMissed = true
          kalmanTracker.onHandMissed()
        }
        processor.updatePredictedRoi(null)
      }
      synchronized(poseKinematicsLock) { lastPoseSampleMs = 0L }
      processor.onPoseHandMissing(settings, nowMs)
      return
    }

    val rawPt = norm(primaryLandmark) ?: return
    val (smoothX, smoothY) = processor.filterPoseHandTip(rawPt.x, rawPt.y, nowMs)
    val poseSpeed =
      synchronized(poseKinematicsLock) {
        val sp =
          if (lastPoseSampleMs > 0L && nowMs > lastPoseSampleMs) {
            val dtSec = ((nowMs - lastPoseSampleMs) / 1000f).coerceAtLeast(0.016f)
            hypot(smoothX - lastPoseSmoothX, smoothY - lastPoseSmoothY) / dtSec
          } else {
            0f
          }
        lastPoseSmoothX = smoothX
        lastPoseSmoothY = smoothY
        lastPoseSampleMs = nowMs
        sp
      }

    val thumbPt =
      norm(pose.getPoseLandmark(if (useLeft) PoseLandmark.LEFT_THUMB else PoseLandmark.RIGHT_THUMB))
    val indexPt =
      norm(pose.getPoseLandmark(if (useLeft) PoseLandmark.LEFT_INDEX else PoseLandmark.RIGHT_INDEX))
    val wristPt =
      norm(pose.getPoseLandmark(if (useLeft) PoseLandmark.LEFT_WRIST else PoseLandmark.RIGHT_WRIST))

    val hasPinchDistance = thumbPt != null && indexPt != null && wristPt != null
    var currentPinchRatio = 0.5f
    var wristAngleRad = 0f
    var wristAngleDeg = 0f
    if (thumbPt != null && indexPt != null && wristPt != null) {
      val palmSpan = hypot(wristPt.x - indexPt.x, wristPt.y - indexPt.y).coerceAtLeast(0.045f)
      val thumbIndexDist = hypot(thumbPt.x - indexPt.x, thumbPt.y - indexPt.y)
      currentPinchRatio = (thumbIndexDist / palmSpan).coerceIn(0f, 2f)
      wristAngleRad = atan2(indexPt.x - wristPt.x, -(indexPt.y - wristPt.y))
      wristAngleDeg = Math.toDegrees(wristAngleRad.toDouble()).toFloat()

      if (
        settings.enableKalmanRoi &&
          (!settings.enableMediaPipeEngine || !mediaPipeEngine.isReady())
      ) {
        val palmCx = (wristPt.x + indexPt.x) * 0.5f
        val palmCy = (wristPt.y + indexPt.y) * 0.5f
        val halfSpan = max(0.16f, palmSpan * 1.45f)
        synchronized(kalmanLock) {
          kalmanTracker.observeHandBounds(
            NormalizedRect(
              left = (palmCx - halfSpan).coerceIn(0f, 1f),
              top = (palmCy - halfSpan).coerceIn(0f, 1f),
              right = (palmCx + halfSpan).coerceIn(0f, 1f),
              bottom = (palmCy + halfSpan).coerceIn(0f, 1f),
            ),
            nowMs = nowMs,
            isHighConfidence = false,
          )
        }
      }
    }
    processor.updatePosePinchRatio(currentPinchRatio)

    val normalizedFrame =
      NormalizedHandFrame(
        source = DetectionSource.POSE_HAND,
        smoothX = smoothX,
        smoothY = smoothY,
        wristAngleRad = wristAngleRad,
        wristAngleDeg = wristAngleDeg,
        fingerCount = -1,
        pinchRatio = currentPinchRatio,
        isPinched = hasPinchDistance && currentPinchRatio < 0.35f,
        isOpenPinch = !hasPinchDistance || currentPinchRatio > 0.52f,
        hasPinchDistance = hasPinchDistance,
        supportsRotaryKnob = false,
        supportsTemporalClassifier = false,
        enforcePalmHoldFingerGate = false,
        pinchConfidence = 0.88f,
        speed = poseSpeed,
      )
    processor.processHandFrame(normalizedFrame, settings, nowMs)
  }

  private fun processFaceResult(
    faces: List<Face>,
    width: Float,
    height: Float,
    preMirrored: Boolean,
    settings: CalibrationSettings,
    nowMs: Long,
  ) {
    val face = faces.maxByOrNull { it.boundingBox.width() * it.boundingBox.height() }
    if (face == null) {
      processor.onNoFaceDetected(settings, nowMs)
      return
    }

    val rawCx = (face.boundingBox.centerX() / width).coerceIn(0f, 1f)
    val cx = if (preMirrored) rawCx else if (settings.mirrorHorizontal) 1f - rawCx else rawCx
    val cy = (face.boundingBox.centerY() / height).coerceIn(0f, 1f)
    processor.updateFaceCenter(NormalizedPoint(cx, cy))

    val rawYaw =
      if (preMirrored) face.headEulerAngleY else -face.headEulerAngleY
    val (yaw, pitch) = processor.filterFaceAngles(rawYaw, face.headEulerAngleX, nowMs)
    handleFaceSignals(
      yaw = yaw,
      pitch = pitch,
      roll = face.headEulerAngleZ,
      leftEye = face.leftEyeOpenProbability,
      rightEye = face.rightEyeOpenProbability,
      settings = settings,
      nowMs = nowMs,
    )
  }

  @VisibleForTesting
  internal fun handleFaceSignals(
    yaw: Float,
    pitch: Float,
    roll: Float,
    leftEye: Float?,
    rightEye: Float?,
    settings: CalibrationSettings,
    nowMs: Long,
  ) {
    processor.handleFaceSignals(yaw, pitch, roll, leftEye, rightEye, settings, nowMs)
  }

  private fun emitTelemetry(
    optDx: Float,
    optDy: Float,
    optEnergy: Float,
    proximityRatio: Float,
    settings: CalibrationSettings,
    nowMs: Long,
  ) {
    onTelemetry(
      processor.buildTelemetrySnapshot(
        optDx = optDx,
        optDy = optDy,
        optEnergy = optEnergy,
        proximityRatio = proximityRatio,
        exposureEv = lowLightController.currentEvIndex,
        isLowLightBoostActive = lowLightController.isLowLightBoostActive,
        thermalThrottled = sensorFusion.isThermalThrottled,
        settings = settings,
        nowMs = nowMs,
      )
    )
  }

  private fun disposeMediaPipeIfClosed() {
    if (isClosed && mediaPipeDisposed.compareAndSet(false, true)) {
      teardownExecutor.execute { runCatching { mediaPipeEngine.close() } }
    }
  }

  private fun releaseMlKitTaskAndMaybeShutdownExecutor() {
    if (pendingMlKitTasks.decrementAndGet() == 0 && detectorsDisposed.get()) {
      closeMlKitDetectorsIfIdle()
    }
  }

  private fun closeMlKitDetectorsIfIdle() {
    if (
      detectorsDisposed.get() &&
        pendingMlKitTasks.get() == 0 &&
        detectorsClosed.compareAndSet(false, true)
    ) {
      mlKitCallbackExecutor.shutdown()
      teardownExecutor.execute {
        runCatching { uprightExtractor.recycle() }
        if (poseDetectorDelegate.isInitialized()) runCatching { poseDetector.close() }
        if (faceDetectorDelegate.isInitialized()) runCatching { faceDetector.close() }
      }
    }
  }

  private fun disposeDetectorsIfClosed() {
    disposeMediaPipeIfClosed()
    if (isClosed && detectorsDisposed.compareAndSet(false, true)) {
      closeMlKitDetectorsIfIdle()
    }
  }

  fun close() {
    val shouldDisposeNow =
      synchronized(lifecycleLock) {
        isClosed = true
        mediaPipeEngine.beginClose()
        inFlightFramesCount.get() == 0
      }
    disposeMediaPipeIfClosed()
    try {
      val modeSnapshot = runCatching { settingsProvider().pointerMode }.getOrDefault(PointerMode.OFF)
      processor.endActivePointerDragForClose(modeSnapshot)
    } finally {
      if (shouldDisposeNow || inFlightFramesCount.get() == 0) {
        disposeDetectorsIfClosed()
      } else {
        // Safety net if an ML Kit task hangs indefinitely after CameraX clearAnalyzer() stops analyze() calls
        teardownExecutor.schedule(
          {
            if (isClosed && !detectorsDisposed.get()) {
              reclaimExpiredLeases(SystemClock.elapsedRealtime())
              forceAbandonAllLeasesOnTeardown()
              disposeDetectorsIfClosed()
            }
          },
          HARD_PIPELINE_ABANDON_MS + 150L,
          TimeUnit.MILLISECONDS,
        )
      }
    }
  }

  @VisibleForTesting
  internal fun injectStalledInFlightFrameForTest(startedAtMs: Long) {
    val token = frameSequence.incrementAndGet()
    inFlightFramesCount.incrementAndGet()
    val released = AtomicBoolean(false)
    activeFrameLeases[token] =
      ActiveFrameLease(startedAtMs) {
        if (released.compareAndSet(false, true)) {
          inFlightFramesCount.decrementAndGet()
        }
      }
  }

  @VisibleForTesting
  internal fun inFlightFrameCountForTest(): Int = inFlightFramesCount.get()

  @VisibleForTesting
  internal fun isDetectorsDisposedForTest(): Boolean = detectorsDisposed.get()

  @VisibleForTesting
  internal fun handleMediaPipeMissForTest(
    settings: CalibrationSettings,
    nowMs: Long,
  ) {
    processor.onMediaPipeTransientMiss()
    processor.resetHandTrackingOutputs(settings, nowMs)
  }

  @VisibleForTesting
  internal fun latestPredictedRoiForTest(): NormalizedRect? = processor.latestPredictedRoi

  @VisibleForTesting
  internal fun telemetrySnapshotForTest(
    settings: CalibrationSettings,
    nowMs: Long,
  ): DetectorTelemetry =
    processor.buildTelemetrySnapshot(
      optDx = 0f,
      optDy = 0f,
      optEnergy = 0f,
      proximityRatio = 0f,
      exposureEv = lowLightController.currentEvIndex,
      isLowLightBoostActive = lowLightController.isLowLightBoostActive,
      thermalThrottled = sensorFusion.isThermalThrottled,
      settings = settings,
      nowMs = nowMs,
    )
}
