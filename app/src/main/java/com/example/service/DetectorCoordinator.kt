package com.example.service

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.util.Log
import androidx.annotation.OptIn
import androidx.annotation.VisibleForTesting
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.CameraState
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.LiveData
import androidx.lifecycle.Observer
import com.example.control.DeviceActionExecutor
import com.example.data.GesturePreferencesRepository
import com.example.model.AnalogControlMode
import com.example.model.AppProfile
import com.example.model.CalibrationSettings
import com.example.model.CustomGestureTemplate
import com.example.model.DetectionSource
import com.example.model.DetectorTelemetry
import com.example.model.DeviceAction
import com.example.model.GestureMappingConfig
import com.example.model.GestureType
import com.example.model.NormalizedPoint
import com.example.model.PipelineStage
import com.example.model.PointerMode
import com.example.model.SpatioTemporalSample
import com.example.vision.HandModelManager
import com.example.vision.HybridGestureAnalyzer
import com.example.vision.LowLightController
import com.example.vision.RawGestureDetection
import com.example.vision.SensorFusionMonitor
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancelChildren
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch

object DetectorCoordinator {
  private const val TAG = "DetectorCoordinator"
  private const val MAX_RECOVERY_ATTEMPTS = 3

  private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)

  private val _sessionState = MutableStateFlow<DetectorSessionState>(DetectorSessionState.Idle)
  val sessionState: StateFlow<DetectorSessionState> = _sessionState.asStateFlow()

  private val _isDetectorActive = MutableStateFlow(false)
  val isDetectorActive: StateFlow<Boolean> = _isDetectorActive.asStateFlow()

  private val _isBackgroundServiceRunning = MutableStateFlow(false)
  val isBackgroundServiceRunning: StateFlow<Boolean> = _isBackgroundServiceRunning.asStateFlow()

  private val _isCameraYielded = MutableStateFlow(false)
  val isCameraYielded: StateFlow<Boolean> = _isCameraYielded.asStateFlow()

  private val _isCameraTransitioning = MutableStateFlow(false)
  val isCameraTransitioning: StateFlow<Boolean> = _isCameraTransitioning.asStateFlow()

  private val _userStoppedDetector = MutableStateFlow(false)
  val userStoppedDetector: StateFlow<Boolean> = _userStoppedDetector.asStateFlow()

  private val _telemetry = MutableStateFlow(DetectorTelemetry())
  val telemetry: StateFlow<DetectorTelemetry> = _telemetry.asStateFlow()

  private val _cameraError = MutableStateFlow<String?>(null)
  val cameraError: StateFlow<String?> = _cameraError.asStateFlow()

  private val _recordingTrail = MutableStateFlow<List<NormalizedPoint>>(emptyList())
  val recordingTrail: StateFlow<List<NormalizedPoint>> = _recordingTrail.asStateFlow()

  private val _recordingSamples = MutableStateFlow<List<SpatioTemporalSample>>(emptyList())
  val recordingSamples: StateFlow<List<SpatioTemporalSample>> = _recordingSamples.asStateFlow()

  @Volatile private var currentSettings = CalibrationSettings()
  @Volatile private var currentMappings: Map<GestureType, GestureMappingConfig> = emptyMap()
  @Volatile private var currentCustomTemplates: List<CustomGestureTemplate> = emptyList()

  private val initialized = AtomicBoolean(false)
  private val initLock = Any()
  private var collectorJobs: List<Job> = emptyList()
  private var cameraExecutor: ExecutorService? = null
  @Volatile private var analyzer: HybridGestureAnalyzer? = null
  private var sensorFusion: SensorFusionMonitor? = null
  private val lowLightController = LowLightController()
  @Volatile private var boundCamera: Camera? = null
  @Volatile private var boundCameraId: String? = null
  private var observedCameraState: LiveData<CameraState>? = null
  private var cameraStateObserver: Observer<CameraState>? = null
  private var previewUseCase: Preview? = null
  private var imageAnalysisUseCase: ImageAnalysis? = null
  private var surfaceProvider: Preview.SurfaceProvider? = null
  @Volatile private var activeLifecycleOwner: LifecycleOwner? = null
  @Volatile private var includePreviewOnRebind = true

  private val mainHandler = Handler(Looper.getMainLooper())
  private var cameraRetryRunnable: Runnable? = null
  private var cameraRecoveryAttempts: Int = 0

  private val availabilityMonitor =
    CameraAvailabilityMonitor(mainHandler) { cameraId ->
      handleCameraHardwareAvailable(cameraId)
    }

  @Volatile private var cachedAppContext: Context? = null
  @Volatile private var bindGeneration: Long = 0L
  @Volatile private var bindInProgress: Boolean = false
  @Volatile private var pendingPreviewAttachAfterBind: Boolean = false
  @Volatile private var softPausedState: Boolean = false
  @Volatile private var isRecordingCustomState: Boolean = false
  @Volatile private var suppressForegroundRebind: Boolean = false
  private var foregroundObserver: LifecycleEventObserver? = null
  private var observedForegroundOwner: LifecycleOwner? = null

  internal fun currentBindGeneration(): Long = bindGeneration

  fun launchBackgroundTask(block: suspend CoroutineScope.() -> Unit): Job =
    scope.launch(Dispatchers.IO, block = block)

  private fun transitionSessionState(newState: DetectorSessionState) {
    _sessionState.value = newState
    when (newState) {
      is DetectorSessionState.Idle -> {
        _isCameraYielded.value = false
        _cameraError.value = null
        if (!_isBackgroundServiceRunning.value) {
          _isDetectorActive.value = false
        }
      }
      is DetectorSessionState.Binding -> {
        _isCameraYielded.value = false
        _cameraError.value = null
      }
      is DetectorSessionState.Active -> {
        _isCameraYielded.value = false
        _cameraError.value = null
        _isDetectorActive.value = true
      }
      is DetectorSessionState.Yielded -> {
        _isCameraYielded.value = true
        _cameraError.value = newState.reason
      }
      is DetectorSessionState.ScreenSleep -> {
        _isCameraYielded.value = false
        _cameraError.value = null
      }
      is DetectorSessionState.Error -> {
        _isCameraYielded.value = false
        _cameraError.value = newState.message
        _isDetectorActive.value = false
      }
    }
  }

  fun isBoundOrBindingTo(lifecycleOwner: LifecycleOwner, includePreview: Boolean): Boolean {
    val camStateType = boundCamera?.cameraInfo?.cameraState?.value?.type
    return (bindInProgress || analyzer != null) &&
      activeLifecycleOwner === lifecycleOwner &&
      includePreviewOnRebind == includePreview &&
      !_isCameraYielded.value &&
      _cameraError.value == null &&
      camStateType != CameraState.Type.CLOSED &&
      camStateType != CameraState.Type.CLOSING
  }

  fun ensureInitialized(context: Context) {
    if (initialized.get()) return
    synchronized(initLock) {
      if (initialized.get()) return
      val appContext = context.applicationContext
      cachedAppContext = appContext
      AppProfileMonitor.init(appContext)
      HandModelManager.ensureAutoDownloadStarted(appContext)
      sensorFusion = SensorFusionMonitor(appContext)
      DeviceActionExecutor.setDragCancelledHandler {
        scope.launch { analyzer?.cancelActivePointerDrag() }
      }
      launchBackgroundTask { DeviceActionExecutor.restorePersistedBrightnessIfNeeded(appContext) }
      val repo = GesturePreferencesRepository(appContext)
      var previousPointerMode: PointerMode? = null
      var previousAnalogMode: AnalogControlMode? = null
      var previousAdaptiveLowLight: Boolean? = null
      collectorJobs =
        listOf(
          scope.launch {
            repo.calibrationFlow.collect { settings ->
              currentSettings = settings
              if (settings.analogControlMode != AnalogControlMode.BRIGHTNESS) {
                launchBackgroundTask { DeviceActionExecutor.clearInAppBrightness(appContext) }
              }
              if (
                previousAnalogMode != null &&
                  previousAnalogMode != settings.analogControlMode &&
                  settings.analogControlMode != AnalogControlMode.VOLUME &&
                  settings.analogControlMode != AnalogControlMode.ROTARY_VOLUME
              ) {
                DeviceActionExecutor.clearAnalogVolumeTracking()
              }
              previousAnalogMode = settings.analogControlMode
              if (previousPointerMode != null && previousPointerMode != settings.pointerMode) {
                analyzer?.endActivePointerDrag()
                if (settings.pointerMode == PointerMode.OFF) {
                  DeviceActionExecutor.updateSystemPointerOverlay(
                    null,
                    PointerMode.OFF,
                    false,
                    false,
                  )
                }
              } else if (settings.pointerMode == PointerMode.OFF) {
                DeviceActionExecutor.updateSystemPointerOverlay(null, PointerMode.OFF, false, false)
              }
              previousPointerMode = settings.pointerMode
              val prevLowLight = previousAdaptiveLowLight
              previousAdaptiveLowLight = settings.adaptiveLowLightEnabled
              if (!settings.adaptiveLowLightEnabled) {
                boundCamera?.let { cam ->
                  lowLightController.updateLuminance(cam, _telemetry.value.meanLuma, enabled = false)
                }
              }
              if (
                prevLowLight != null &&
                  prevLowLight != settings.adaptiveLowLightEnabled &&
                  analyzer != null &&
                  !bindInProgress
              ) {
                val owner = activeLifecycleOwner
                if (owner != null && owner.lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)) {
                  bindCameraInternal(
                    context = appContext,
                    lifecycleOwner = owner,
                    includePreview = includePreviewOnRebind || surfaceProvider != null,
                    isRecovery = false,
                  )
                }
              }
            }
          },
          scope.launch {
            repo.mappingsFlow.collect { list -> currentMappings = list.associateBy { it.gesture } }
          },
          scope.launch {
            repo.customTemplatesFlow.collect { list -> currentCustomTemplates = list }
          },
        )
      availabilityMonitor.register(appContext)
      initialized.set(true)
    }
  }

  fun activeAppProfile(): AppProfile {
    val settings = currentSettings
    return if (settings.autoSwitchAppProfiles) {
      val detected = AppProfileMonitor.detectedProfile.value
      if (detected != AppProfile.GENERAL) detected else settings.manualProfileOverride
    } else {
      settings.manualProfileOverride
    }
  }

  fun setRecordingCustomGesture(recording: Boolean) {
    isRecordingCustomState = recording
    if (!recording) {
      _recordingTrail.value = emptyList()
      _recordingSamples.value = emptyList()
    }
    analyzer?.setRecordingMode(recording)
  }

  fun snapshotRecordedTrajectory(): List<NormalizedPoint> =
    analyzer?.getRecordedTrajectory()?.first ?: _recordingTrail.value

  fun snapshotRecordedSamples(): List<SpatioTemporalSample> =
    analyzer?.getRecordedTrajectory()?.second ?: _recordingSamples.value

  fun setUserStoppedDetector(stopped: Boolean) {
    _userStoppedDetector.value = stopped
    if (stopped) {
      cancelPendingCameraRecovery()
      softPausedState = false
    }
  }

  fun setSuppressForegroundRebind(suppress: Boolean) {
    suppressForegroundRebind = suppress
  }

  fun setBackgroundServiceRunning(running: Boolean) {
    _isBackgroundServiceRunning.value = running
    if (running) {
      _userStoppedDetector.value = false
      _isDetectorActive.value = true
    }
  }

  fun hasAttachedPreviewSurface(): Boolean = surfaceProvider != null

  fun downloadHandModel(context: Context) {
    val appContext = context.applicationContext
    launchBackgroundTask { HandModelManager.downloadOfficialModel(appContext) }
  }

  fun toggleUserSoftPause(): Boolean {
    val paused =
      analyzer?.toggleUserSoftPause()
        ?: run {
          val next = !softPausedState
          softPausedState = next
          _telemetry.value =
            _telemetry.value.copy(
              isUserSoftPaused = next,
              pipelineStage =
                if (next) PipelineStage.SLEEP_USER_PAUSED else PipelineStage.ACTIVE_TRACKING,
            )
          next
        }
    softPausedState = paused
    syncActiveSoftPauseState(paused)
    if (paused) {
      DeviceActionExecutor.updateSystemPointerOverlay(null, PointerMode.OFF, false, false)
      DeviceActionExecutor.clearWindowBrightnessOnly()
      cachedAppContext?.let { appCtx ->
        launchBackgroundTask { DeviceActionExecutor.clearInAppBrightness(appCtx) }
      }
    }
    return paused
  }

  fun setUserSoftPaused(paused: Boolean) {
    softPausedState = paused
    val activeAnalyzer = analyzer
    if (activeAnalyzer != null) {
      activeAnalyzer.setUserSoftPaused(paused)
    } else {
      _telemetry.value =
        _telemetry.value.copy(
          isUserSoftPaused = paused,
          pipelineStage =
            if (paused) PipelineStage.SLEEP_USER_PAUSED else PipelineStage.ACTIVE_TRACKING,
        )
    }
    syncActiveSoftPauseState(paused)
    if (paused) {
      DeviceActionExecutor.updateSystemPointerOverlay(null, PointerMode.OFF, false, false)
      DeviceActionExecutor.clearWindowBrightnessOnly()
      cachedAppContext?.let { appCtx ->
        launchBackgroundTask { DeviceActionExecutor.clearInAppBrightness(appCtx) }
      }
    }
  }

  private fun syncActiveSoftPauseState(paused: Boolean) {
    val cur = _sessionState.value
    if (cur is DetectorSessionState.Active) {
      _sessionState.value = cur.copy(isSoftPaused = paused)
    }
  }

  private fun hasCameraPermission(context: Context): Boolean =
    ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
      PackageManager.PERMISSION_GRANTED

  /**
   * Attaches or detaches the live CameraX Preview without destroying [HybridGestureAnalyzer]
   * when an active [imageAnalysisUseCase] is already bound. Falls back to full camera rebind
   * only when incremental binding fails on constrained Camera2 hardware.
   */
  fun attachPreviewSurface(provider: Preview.SurfaceProvider?) {
    surfaceProvider = provider
    if (provider != null) {
      includePreviewOnRebind = true
      val existingPreview = previewUseCase
      if (existingPreview != null) {
        pendingPreviewAttachAfterBind = false
        existingPreview.surfaceProvider = provider
        val cur = _sessionState.value
        if (cur is DetectorSessionState.Active && !cur.includePreview) {
          _sessionState.value = cur.copy(includePreview = true)
        }
        return
      }

      pendingPreviewAttachAfterBind = true
      val owner = activeLifecycleOwner
      val ctx = cachedAppContext
      val existingAnalysis = imageAnalysisUseCase
      if (
        owner != null &&
          ctx != null &&
          (_isDetectorActive.value || _isCameraYielded.value) &&
          !bindInProgress &&
          owner.lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)
      ) {
        if (existingAnalysis != null && analyzer != null) {
          pendingPreviewAttachAfterBind = false
          attachPreviewIncrementally(ctx, owner, existingAnalysis, provider)
        } else {
          pendingPreviewAttachAfterBind = false
          bindCamera(ctx, owner, includePreview = true)
        }
      }
      return
    }

    pendingPreviewAttachAfterBind = false
    includePreviewOnRebind = false
    val prevPreview = previewUseCase
    prevPreview?.surfaceProvider = null
    if (prevPreview != null) {
      previewUseCase = null
      val ctx = cachedAppContext
      val genAtDetach = bindGeneration
      if (ctx != null) {
        val providerFuture = ProcessCameraProvider.getInstance(ctx)
        providerFuture.addListener(
          {
            if (bindGeneration == genAtDetach) {
              runCatching { providerFuture.get().unbind(prevPreview) }
            }
          },
          ContextCompat.getMainExecutor(ctx),
        )
      }
      val cur = _sessionState.value
      if (cur is DetectorSessionState.Active) {
        _sessionState.value = cur.copy(includePreview = false)
      }
    }
  }

  private fun attachPreviewIncrementally(
    appContext: Context,
    owner: LifecycleOwner,
    expectedAnalysis: ImageAnalysis,
    provider: Preview.SurfaceProvider,
  ) {
    val genAtStart = bindGeneration
    val providerFuture = ProcessCameraProvider.getInstance(appContext)
    providerFuture.addListener(
      {
        if (
          bindGeneration != genAtStart ||
            activeLifecycleOwner !== owner ||
            surfaceProvider !== provider ||
            imageAnalysisUseCase !== expectedAnalysis ||
            analyzer == null ||
            bindInProgress ||
            !owner.lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)
        ) {
          return@addListener
        }
        val existingPreview = previewUseCase
        if (existingPreview != null) {
          existingPreview.surfaceProvider = provider
          return@addListener
        }
        val cameraProvider =
          runCatching { providerFuture.get() }.getOrNull() ?: return@addListener
        if (!cameraProvider.isBound(expectedAnalysis)) {
          bindCamera(appContext, owner, includePreview = true)
          return@addListener
        }

        val newPreview =
          Preview.Builder()
            .setResolutionSelector(buildCameraResolutionSelector(targetSize = android.util.Size(640, 480)))
            .build()
            .apply { surfaceProvider = provider }
        try {
          val selector =
            if (cameraProvider.hasCamera(CameraSelector.DEFAULT_FRONT_CAMERA)) {
              CameraSelector.DEFAULT_FRONT_CAMERA
            } else {
              CameraSelector.DEFAULT_BACK_CAMERA
            }
          previewUseCase = newPreview
          val updatedCamera = cameraProvider.bindToLifecycle(owner, selector, newPreview)
          boundCamera = updatedCamera
          boundCameraId =
            runCatching { Camera2CameraInfo.from(updatedCamera.cameraInfo).cameraId }.getOrNull()
              ?: boundCameraId
              ?: availabilityMonitor.watchedCameraId
          lowLightController.attachCamera(
            camera = updatedCamera,
            lifecycleOwner = owner,
            enabled = currentSettings.adaptiveLowLightEnabled,
          )
          detachCameraStateObserver()
          val camStateLiveData = updatedCamera.cameraInfo.cameraState
          val camStateObs =
            Observer<CameraState> { camState ->
              handleCameraStateChanged(appContext, owner, camState, genAtStart)
            }
          observedCameraState = camStateLiveData
          cameraStateObserver = camStateObs
          camStateLiveData.observe(owner, camStateObs)
          val cur = _sessionState.value
          if (cur is DetectorSessionState.Active && cur.generation == genAtStart) {
            _sessionState.value = cur.copy(includePreview = true)
          }
        } catch (t: Throwable) {
          Log.w(TAG, "Incremental preview attach unsupported, falling back to full rebind", t)
          previewUseCase = null
          runCatching { cameraProvider.unbind(newPreview) }
          bindCamera(appContext, owner, includePreview = true)
        }
      },
      ContextCompat.getMainExecutor(appContext),
    )
  }

  private fun detachForegroundLifecycle(onlyForOwner: LifecycleOwner? = null) {
    val existingOwner = observedForegroundOwner
    val existingObserver = foregroundObserver
    if (
      existingOwner != null &&
        existingObserver != null &&
        (onlyForOwner == null || onlyForOwner === existingOwner)
    ) {
      foregroundObserver = null
      observedForegroundOwner = null
      if (Looper.myLooper() == Looper.getMainLooper()) {
        runCatching { existingOwner.lifecycle.removeObserver(existingObserver) }
      } else {
        mainHandler.post { runCatching { existingOwner.lifecycle.removeObserver(existingObserver) } }
      }
    }
  }

  private fun attachForegroundLifecycle(appContext: Context, lifecycleOwner: LifecycleOwner) {
    if (lifecycleOwner is GestureDetectorService) {
      detachForegroundLifecycle()
      return
    }
    if (observedForegroundOwner === lifecycleOwner && foregroundObserver != null) {
      return
    }
    detachForegroundLifecycle()
    val observer = LifecycleEventObserver { source, event ->
      when (event) {
        Lifecycle.Event.ON_START -> {
          if (activeLifecycleOwner === source && _isDetectorActive.value) {
            sensorFusion?.start()
            if (
              !suppressForegroundRebind &&
                !_userStoppedDetector.value &&
                !bindInProgress &&
                (_isCameraYielded.value || analyzer == null)
            ) {
              bindCameraInternal(
                context = appContext,
                lifecycleOwner = source,
                includePreview = includePreviewOnRebind || surfaceProvider != null,
                isRecovery = _isCameraYielded.value,
              )
            }
          }
        }
        Lifecycle.Event.ON_STOP -> {
          if (!_isBackgroundServiceRunning.value && activeLifecycleOwner === source) {
            bindInProgress = false
            pendingPreviewAttachAfterBind = false
            if (_sessionState.value is DetectorSessionState.Binding) {
              transitionSessionState(DetectorSessionState.Idle)
            }
            cancelPendingCameraRecovery()
            sensorFusion?.stop()
            analyzer?.resetTransientStateOnStop()
            DeviceActionExecutor.updateSystemPointerOverlay(null, PointerMode.OFF, false, false)
            DeviceActionExecutor.clearWindowBrightnessOnly()
            launchBackgroundTask { DeviceActionExecutor.clearInAppBrightness(appContext) }
          }
        }
        Lifecycle.Event.ON_DESTROY -> {
          detachForegroundLifecycle(source)
          if (!_isBackgroundServiceRunning.value && activeLifecycleOwner === source) {
            unbindCamera(appContext, source)
          }
        }
        else -> Unit
      }
    }
    lifecycleOwner.lifecycle.addObserver(observer)
    foregroundObserver = observer
    observedForegroundOwner = lifecycleOwner
  }

  fun bindCamera(
    context: Context,
    lifecycleOwner: LifecycleOwner,
    includePreview: Boolean,
  ) {
    cameraRecoveryAttempts = 0
    cancelPendingCameraRecovery()
    bindCameraInternal(context, lifecycleOwner, includePreview, isRecovery = false)
  }

  @OptIn(ExperimentalCamera2Interop::class)
  private fun bindCameraInternal(
    context: Context,
    lifecycleOwner: LifecycleOwner,
    includePreview: Boolean,
    isRecovery: Boolean,
  ) {
    ensureInitialized(context)
    val appContext = context.applicationContext
    if (!hasCameraPermission(appContext)) {
      cancelPendingCameraRecovery()
      bindInProgress = false
      transitionSessionState(DetectorSessionState.Error("Permiso de cámara requerido o revocado"))
      return
    }
    if (!availabilityMonitor.isRegistered()) {
      availabilityMonitor.register(appContext)
    }
    val effectiveIncludePreview =
      includePreview && (!(lifecycleOwner is GestureDetectorService) || surfaceProvider != null)
    val wasYielded = _isCameraYielded.value
    val generation = ++bindGeneration
    bindInProgress = true
    _isCameraTransitioning.value = false
    _userStoppedDetector.value = false
    activeLifecycleOwner = lifecycleOwner
    includePreviewOnRebind = effectiveIncludePreview
    if (!wasYielded) {
      transitionSessionState(
        DetectorSessionState.Binding(lifecycleOwner, effectiveIncludePreview, generation)
      )
    }
    attachForegroundLifecycle(appContext, lifecycleOwner)
    sensorFusion?.start()

    val providerFuture = ProcessCameraProvider.getInstance(appContext)
    providerFuture.addListener(
      {
        try {
          if (bindGeneration != generation || activeLifecycleOwner !== lifecycleOwner) {
            return@addListener
          }
          if (!lifecycleOwner.lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)) {
            bindInProgress = false
            if (_sessionState.value is DetectorSessionState.Binding) {
              transitionSessionState(DetectorSessionState.Idle)
            }
            if (!_isBackgroundServiceRunning.value) {
              sensorFusion?.stop()
            }
            return@addListener
          }

          val cameraProvider = providerFuture.get()
          val executor =
            cameraExecutor?.takeIf { !it.isShutdown && !it.isTerminated }
              ?: Executors.newSingleThreadExecutor().also { cameraExecutor = it }

          detachCameraStateObserver()
          imageAnalysisUseCase?.clearAnalyzer()
          imageAnalysisUseCase = null
          analyzer?.close()
          analyzer = null
          val previousCamera = boundCamera
          boundCamera = null
          lowLightController.reset(previousCamera)
          val fusion =
            sensorFusion
              ?: SensorFusionMonitor(appContext).also {
                sensorFusion = it
                it.start()
              }

          var createdAnalyzer: HybridGestureAnalyzer? = null
          fun isCurrentAnalyzer(): Boolean =
            createdAnalyzer != null && analyzer === createdAnalyzer && bindGeneration == generation

          val hybridAnalyzer =
            HybridGestureAnalyzer(
              context = appContext,
              sensorFusion = fusion,
              lowLightController = lowLightController,
              settingsProvider = { currentSettings },
              customTemplatesProvider = {
                val profile = activeAppProfile()
                currentCustomTemplates.filter { it.isEnabledForProfile(profile) }
              },
              actionForGestureProvider = { gesture -> resolveActionForGesture(gesture) },
              onTelemetry = { telemetry ->
                if (!isCurrentAnalyzer()) return@HybridGestureAnalyzer
                _telemetry.value = telemetry
              },
              onGestureDetected = { detection ->
                if (!isCurrentAnalyzer()) return@HybridGestureAnalyzer
                handleGestureDetection(appContext, detection)
              },
              onCustomGestureDetected = { template, conf ->
                if (!isCurrentAnalyzer()) return@HybridGestureAnalyzer
                handleCustomGestureDetection(appContext, template, conf)
              },
              onAnalogLevelChanged = { mode, level ->
                if (!isCurrentAnalyzer()) return@HybridGestureAnalyzer
                when (mode) {
                  AnalogControlMode.VOLUME,
                  AnalogControlMode.ROTARY_VOLUME ->
                    DeviceActionExecutor.applyContinuousVolume(appContext, level)
                  AnalogControlMode.BRIGHTNESS ->
                    DeviceActionExecutor.applyContinuousBrightness(appContext, level)
                  AnalogControlMode.OFF -> Unit
                }
              },
              onPointerPositionUpdated = { pos, pointerMode, isPinching, isDragging ->
                if (!isCurrentAnalyzer()) return@HybridGestureAnalyzer
                DeviceActionExecutor.updateSystemPointerOverlay(
                  pos = pos,
                  pointerMode = pointerMode,
                  isPinching = isPinching,
                  isDragging = isDragging,
                )
              },
              onPointerTap = { pos, pointerMode ->
                if (!isCurrentAnalyzer()) return@HybridGestureAnalyzer
                DeviceActionExecutor.executePointerTap(
                  context = appContext,
                  normalizedX = pos.x,
                  normalizedY = pos.y,
                  pointerMode = pointerMode,
                  hapticEnabled = currentSettings.hapticFeedback,
                  activeProfile = activeAppProfile(),
                )
              },
              onPointerDragStart = { pos, pointerMode ->
                if (!isCurrentAnalyzer()) return@HybridGestureAnalyzer
                DeviceActionExecutor.startPointerDrag(
                  context = appContext,
                  pos = pos,
                  pointerMode = pointerMode,
                  hapticEnabled = currentSettings.hapticFeedback,
                  activeProfile = activeAppProfile(),
                )
              },
              onPointerDragMove = { pos, _ ->
                if (!isCurrentAnalyzer()) return@HybridGestureAnalyzer
                DeviceActionExecutor.movePointerDrag(pos)
              },
              onPointerDragEnd = { pos, _ ->
                if (!isCurrentAnalyzer()) return@HybridGestureAnalyzer
                DeviceActionExecutor.endPointerDrag(pos)
              },
              onLuminanceSampled = { luma ->
                if (!isCurrentAnalyzer()) return@HybridGestureAnalyzer
                lowLightController.updateLuminance(
                  camera = boundCamera,
                  meanLuma = luma,
                  enabled = currentSettings.adaptiveLowLightEnabled,
                )
              },
              onRecordingPointsUpdated = { pts, samples ->
                if (!isCurrentAnalyzer()) return@HybridGestureAnalyzer
                _recordingTrail.value = pts
                _recordingSamples.value = samples
              },
              onWakeUnlocked = {
                if (!isCurrentAnalyzer()) return@HybridGestureAnalyzer
                pulseWakeFeedback(appContext)
              },
              initialSoftPaused = softPausedState,
              initialRecording = isRecordingCustomState,
              onSoftPauseChanged = { paused ->
                if (!isCurrentAnalyzer()) return@HybridGestureAnalyzer
                softPausedState = paused
                syncActiveSoftPauseState(paused)
              },
              onAnalogDisengaged = {
                if (!isCurrentAnalyzer()) return@HybridGestureAnalyzer
                DeviceActionExecutor.resetAnalogStepTracking()
              },
            )
          createdAnalyzer = hybridAnalyzer
          analyzer = hybridAnalyzer

          val resolutionSelector =
            buildCameraResolutionSelector(targetSize = android.util.Size(640, 480))

          val hasFrontCamera = cameraProvider.hasCamera(CameraSelector.DEFAULT_FRONT_CAMERA)
          val cameraSelector =
            if (hasFrontCamera) {
              CameraSelector.DEFAULT_FRONT_CAMERA
            } else {
              CameraSelector.DEFAULT_BACK_CAMERA
            }

          val analysisBuilder =
            ImageAnalysis.Builder()
              .setResolutionSelector(resolutionSelector)
              .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
              .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
          lowLightController.configureImageAnalysisExtender(
            builder = analysisBuilder,
            enabled = currentSettings.adaptiveLowLightEnabled,
            context = appContext,
            preferFrontCamera = hasFrontCamera,
          )
          val imageAnalysis = analysisBuilder.build().also { it.setAnalyzer(executor, hybridAnalyzer) }
          imageAnalysisUseCase = imageAnalysis

          val attachPreviewNow =
            if (lifecycleOwner is GestureDetectorService) {
              surfaceProvider != null &&
                (effectiveIncludePreview || pendingPreviewAttachAfterBind || includePreviewOnRebind)
            } else {
              includePreviewOnRebind || pendingPreviewAttachAfterBind || surfaceProvider != null
            }
          includePreviewOnRebind = attachPreviewNow
          pendingPreviewAttachAfterBind = false

          cameraProvider.unbindAll()

          val camera =
            if (attachPreviewNow) {
              val preview =
                Preview.Builder()
                  .setResolutionSelector(buildCameraResolutionSelector(targetSize = android.util.Size(640, 480)))
                  .build()
              preview.surfaceProvider = surfaceProvider
              previewUseCase = preview
              cameraProvider.bindToLifecycle(lifecycleOwner, cameraSelector, preview, imageAnalysis)
            } else {
              previewUseCase = null
              cameraProvider.bindToLifecycle(lifecycleOwner, cameraSelector, imageAnalysis)
            }

          boundCamera = camera
          boundCameraId =
            runCatching { Camera2CameraInfo.from(camera.cameraInfo).cameraId }.getOrNull()
              ?: availabilityMonitor.watchedCameraId
          lowLightController.attachCamera(
            camera = camera,
            lifecycleOwner = lifecycleOwner,
            enabled = currentSettings.adaptiveLowLightEnabled,
          )

          val camStateLiveData = camera.cameraInfo.cameraState
          val camStateObs =
            Observer<CameraState> { camState ->
              handleCameraStateChanged(appContext, lifecycleOwner, camState, generation)
            }
          observedCameraState = camStateLiveData
          cameraStateObserver = camStateObs
          camStateLiveData.observe(lifecycleOwner, camStateObs)

          cameraRecoveryAttempts = 0
          if (bindGeneration == generation) bindInProgress = false
          transitionSessionState(
            DetectorSessionState.Active(
              owner = lifecycleOwner,
              includePreview = attachPreviewNow,
              generation = generation,
              isSoftPaused = softPausedState,
            )
          )
          val deferredProvider = surfaceProvider
          if (
            pendingPreviewAttachAfterBind &&
              previewUseCase == null &&
              deferredProvider != null &&
              ownerIsStarted(lifecycleOwner)
          ) {
            pendingPreviewAttachAfterBind = false
            attachPreviewIncrementally(appContext, lifecycleOwner, imageAnalysis, deferredProvider)
          }
        } catch (e: Exception) {
          Log.e(TAG, "Failed to bind camera", e)
          handleBindFailure(
            appContext = appContext,
            lifecycleOwner = lifecycleOwner,
            includePreview = includePreview,
            generation = generation,
            error = e,
            isRecovery = isRecovery,
            wasYielded = wasYielded,
            providerFuture = providerFuture,
          )
        }
      },
      ContextCompat.getMainExecutor(appContext),
    )
  }

  private fun handleBindFailure(
    appContext: Context,
    lifecycleOwner: LifecycleOwner,
    includePreview: Boolean,
    generation: Long,
    error: Exception,
    isRecovery: Boolean,
    wasYielded: Boolean,
    providerFuture: com.google.common.util.concurrent.ListenableFuture<ProcessCameraProvider>?,
  ) {
    if (bindGeneration != generation) return
    bindInProgress = false
    pendingPreviewAttachAfterBind = false
    detachCameraStateObserver()
    imageAnalysisUseCase?.clearAnalyzer()
    imageAnalysisUseCase = null
    val failedAnalyzer = analyzer
    analyzer = null
    failedAnalyzer?.setRecordingMode(false)
    failedAnalyzer?.close()
    val failedCamera = boundCamera
    boundCamera = null
    boundCameraId = null
    previewUseCase = null
    lowLightController.reset(failedCamera)
    sensorFusion?.stop()
    if (providerFuture != null) {
      runCatching { providerFuture.get().unbindAll() }
    }
    if (error is SecurityException || !hasCameraPermission(appContext)) {
      cancelPendingCameraRecovery()
      transitionSessionState(DetectorSessionState.Error("Permiso de cámara requerido o revocado"))
      return
    }
    val canRetryInitialTransient = !isRecovery && !wasYielded && cameraRecoveryAttempts < 1
    if (
      (canRetryInitialTransient ||
        ((isRecovery || wasYielded) && cameraRecoveryAttempts < MAX_RECOVERY_ATTEMPTS)) &&
        !_userStoppedDetector.value &&
        lifecycleOwner.lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)
    ) {
      val attempt = ++cameraRecoveryAttempts
      _isDetectorActive.value = _isBackgroundServiceRunning.value
      transitionSessionState(
        DetectorSessionState.Yielded(
          owner = lifecycleOwner,
          reason = "Esperando disponibilidad de cámara...",
          retryAttempt = attempt,
        )
      )
      scheduleCameraRecoveryBind(
        appContext = appContext,
        lifecycleOwner = lifecycleOwner,
        includePreview = effectiveIncludePreviewForRecovery(lifecycleOwner, includePreview),
        delayMs = 500L * attempt,
      )
    } else {
      cancelPendingCameraRecovery()
      transitionSessionState(
        DetectorSessionState.Error(error.localizedMessage ?: "Error al iniciar la cámara frontal")
      )
    }
  }

  private fun buildCameraResolutionSelector(
    targetSize: android.util.Size? = null,
  ): ResolutionSelector =
    ResolutionSelector.Builder()
      .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
      .apply {
        if (targetSize != null) {
          setResolutionStrategy(
            ResolutionStrategy(
              targetSize,
              ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER,
            )
          )
        }
      }
      .build()

  private fun effectiveIncludePreviewForRecovery(
    lifecycleOwner: LifecycleOwner,
    includePreview: Boolean,
  ): Boolean =
    includePreview && (!(lifecycleOwner is GestureDetectorService) || surfaceProvider != null)

  private fun handleCameraStateChanged(
    appContext: Context,
    lifecycleOwner: LifecycleOwner,
    camState: CameraState,
    generation: Long,
  ) {
    if (bindGeneration != generation) return
    val err = camState.error
    when {
      camState.type == CameraState.Type.OPEN -> {
        cancelPendingCameraRecovery()
        cameraRecoveryAttempts = 0
        transitionSessionState(
          DetectorSessionState.Active(
            owner = lifecycleOwner,
            includePreview = includePreviewOnRebind,
            generation = generation,
            isSoftPaused = softPausedState,
          )
        )
      }
      err != null &&
        (err.code == CameraState.ERROR_CAMERA_IN_USE ||
          err.code == CameraState.ERROR_MAX_CAMERAS_IN_USE) -> {
        transitionSessionState(
          DetectorSessionState.Yielded(
            owner = lifecycleOwner,
            reason = "Cámara cedida temporalmente a otra app",
            retryAttempt = cameraRecoveryAttempts,
          )
        )
      }
      err != null && err.code == CameraState.ERROR_CAMERA_DISABLED -> {
        if (!hasCameraPermission(appContext)) {
          cancelPendingCameraRecovery()
          transitionSessionState(
            DetectorSessionState.Error("Permiso de cámara requerido o revocado")
          )
        } else {
          transitionSessionState(
            DetectorSessionState.Yielded(
              owner = lifecycleOwner,
              reason = "Cámara desactivada por el sistema o privacidad",
              retryAttempt = cameraRecoveryAttempts,
            )
          )
        }
      }
      err != null &&
        (err.code == CameraState.ERROR_DO_NOT_DISTURB_MODE_ENABLED ||
          err.code == CameraState.ERROR_OTHER_RECOVERABLE_ERROR) -> {
        transitionSessionState(
          DetectorSessionState.Yielded(
            owner = lifecycleOwner,
            reason = "Cámara pausada temporalmente; esperando recuperación",
            retryAttempt = cameraRecoveryAttempts,
          )
        )
      }
      err != null &&
        (err.code == CameraState.ERROR_STREAM_CONFIG ||
          err.code == CameraState.ERROR_CAMERA_FATAL_ERROR) -> {
        if (
          !_userStoppedDetector.value &&
            cameraRecoveryAttempts < 2 &&
            lifecycleOwner.lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)
        ) {
          val attempt = ++cameraRecoveryAttempts
          transitionSessionState(
            DetectorSessionState.Yielded(
              owner = lifecycleOwner,
              reason = "Reiniciando cámara tras error temporal...",
              retryAttempt = attempt,
            )
          )
          scheduleCameraRecoveryBind(
            appContext = appContext,
            lifecycleOwner = lifecycleOwner,
            includePreview = effectiveIncludePreviewForRecovery(lifecycleOwner, includePreviewOnRebind),
            delayMs = 700L * attempt,
          )
        } else {
          cancelPendingCameraRecovery()
          transitionSessionState(
            DetectorSessionState.Error("Error de configuración o hardware de cámara")
          )
        }
      }
    }
  }

  private fun handleCameraHardwareAvailable(cameraId: String) {
    val appContext = cachedAppContext ?: return
    val expectedId = boundCameraId ?: availabilityMonitor.watchedCameraId
    if (
      cameraId == expectedId &&
        _isCameraYielded.value &&
        !_userStoppedDetector.value &&
        !bindInProgress
    ) {
      if (!hasCameraPermission(appContext)) {
        cancelPendingCameraRecovery()
        transitionSessionState(
          DetectorSessionState.Error("Permiso de cámara requerido o revocado")
        )
        return
      }
      val owner = activeLifecycleOwner
      if (owner != null && owner.lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)) {
        val camType = boundCamera?.cameraInfo?.cameraState?.value?.type
        when (camType) {
          CameraState.Type.OPEN,
          CameraState.Type.OPENING -> {
            cancelPendingCameraRecovery()
            cameraRecoveryAttempts = 0
            transitionSessionState(
              DetectorSessionState.Active(
                owner = owner,
                includePreview = includePreviewOnRebind,
                generation = bindGeneration,
                isSoftPaused = softPausedState,
              )
            )
          }
          else -> {
            // Respect CameraX PENDING_OPEN native reopen by giving it a longer grace window
            val delayMs = CameraAvailabilityMonitor.recoveryDelayForState(camType)
            scheduleCameraRecoveryBind(
              appContext = appContext,
              lifecycleOwner = owner,
              includePreview = effectiveIncludePreviewForRecovery(owner, includePreviewOnRebind),
              delayMs = delayMs,
            )
          }
        }
      }
    }
  }

  private fun scheduleCameraRecoveryBind(
    appContext: Context,
    lifecycleOwner: LifecycleOwner,
    includePreview: Boolean,
    delayMs: Long,
  ) {
    cancelPendingCameraRecovery()
    if (!hasCameraPermission(appContext)) {
      transitionSessionState(DetectorSessionState.Error("Permiso de cámara requerido o revocado"))
      return
    }
    val runnable = Runnable {
      cameraRetryRunnable = null
      val owner = activeLifecycleOwner ?: return@Runnable
      if (
        owner === lifecycleOwner &&
          !_userStoppedDetector.value &&
          !bindInProgress &&
          _isCameraYielded.value &&
          owner.lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)
      ) {
        if (!hasCameraPermission(appContext)) {
          transitionSessionState(
            DetectorSessionState.Error("Permiso de cámara requerido o revocado")
          )
          return@Runnable
        }
        val curType = boundCamera?.cameraInfo?.cameraState?.value?.type
        if (curType == CameraState.Type.OPEN || curType == CameraState.Type.OPENING) {
          cameraRecoveryAttempts = 0
          transitionSessionState(
            DetectorSessionState.Active(
              owner = owner,
              includePreview = includePreviewOnRebind,
              generation = bindGeneration,
              isSoftPaused = softPausedState,
            )
          )
        } else {
          val resolvedPreview = effectiveIncludePreviewForRecovery(owner, includePreview)
          bindCameraInternal(appContext, owner, resolvedPreview, isRecovery = true)
        }
      }
    }
    cameraRetryRunnable = runnable
    mainHandler.postDelayed(runnable, delayMs)
  }

  private fun cancelPendingCameraRecovery() {
    cameraRetryRunnable?.let { mainHandler.removeCallbacks(it) }
    cameraRetryRunnable = null
  }

  fun onScreenOffHardwareSleep(context: Context, lifecycleOwner: LifecycleOwner) {
    val appContext = context.applicationContext
    val preservedSoftPause = softPausedState
    analyzer?.endActivePointerDrag()
    DeviceActionExecutor.updateSystemPointerOverlay(null, PointerMode.OFF, false, false)
    DeviceActionExecutor.clearWindowBrightnessOnly()
    launchBackgroundTask { DeviceActionExecutor.clearInAppBrightness(appContext) }
    unbindCameraInternal(
      context = appContext,
      lifecycleOwner = lifecycleOwner,
      enteringScreenSleep = true,
      onAfterUnbind = null,
    )
    softPausedState = preservedSoftPause
    transitionSessionState(DetectorSessionState.ScreenSleep(preservedSoftPause))
    _telemetry.value =
      DetectorTelemetry(
        pipelineStage = PipelineStage.SLEEP_SCREEN_OFF,
        isUserSoftPaused = preservedSoftPause,
      )
  }

  fun unbindCamera(
    context: Context,
    lifecycleOwner: LifecycleOwner? = null,
    onAfterUnbind: (() -> Unit)? = null,
  ) {
    unbindCameraInternal(
      context = context,
      lifecycleOwner = lifecycleOwner,
      enteringScreenSleep = false,
      onAfterUnbind = onAfterUnbind,
    )
  }

  private fun unbindCameraInternal(
    context: Context,
    lifecycleOwner: LifecycleOwner?,
    enteringScreenSleep: Boolean,
    onAfterUnbind: (() -> Unit)?,
  ) {
    val isStoppingFromScreenSleep =
      !enteringScreenSleep &&
        activeLifecycleOwner == null &&
        _sessionState.value is DetectorSessionState.ScreenSleep &&
        !_isBackgroundServiceRunning.value
    if (
      lifecycleOwner != null &&
        activeLifecycleOwner !== lifecycleOwner &&
        !isStoppingFromScreenSleep
    ) {
      onAfterUnbind?.invoke()
      return
    }
    val appContext = context.applicationContext
    val unbindGen = ++bindGeneration
    bindInProgress = false
    pendingPreviewAttachAfterBind = false
    cancelPendingCameraRecovery()
    cameraRecoveryAttempts = 0
    detachCameraStateObserver()
    detachForegroundLifecycle(lifecycleOwner)
    activeLifecycleOwner = null
    val oldCamera = boundCamera
    boundCamera = null
    boundCameraId = null
    previewUseCase = null
    imageAnalysisUseCase?.clearAnalyzer()
    imageAnalysisUseCase = null
    val oldAnalyzer = analyzer
    analyzer = null
    isRecordingCustomState = false
    oldAnalyzer?.setRecordingMode(false)
    oldAnalyzer?.close()
    _recordingTrail.value = emptyList()
    _recordingSamples.value = emptyList()
    lowLightController.reset(oldCamera)
    sensorFusion?.stop()
    DeviceActionExecutor.updateSystemPointerOverlay(null, PointerMode.OFF, false, false)
    DeviceActionExecutor.clearAnalogVolumeTracking()
    DeviceActionExecutor.clearWindowBrightnessOnly()
    launchBackgroundTask { DeviceActionExecutor.clearInAppBrightness(appContext) }
    transitionSessionState(DetectorSessionState.Idle)
    if (!_isBackgroundServiceRunning.value) {
      _isDetectorActive.value = false
      softPausedState = false
      _telemetry.value = DetectorTelemetry()
      availabilityMonitor.unregister(appContext)
    } else if (_userStoppedDetector.value) {
      softPausedState = false
    }
    val providerFuture = ProcessCameraProvider.getInstance(appContext)
    _isCameraTransitioning.value = true
    providerFuture.addListener(
      {
        try {
          if (bindGeneration == unbindGen) {
            runCatching { providerFuture.get().unbindAll() }
          }
        } finally {
          if (bindGeneration == unbindGen) {
            _isCameraTransitioning.value = false
          }
          onAfterUnbind?.invoke()
        }
      },
      ContextCompat.getMainExecutor(appContext),
    )
  }

  fun reportCameraError(message: String?) {
    _cameraError.value = message
    if (message != null && !_isCameraYielded.value) {
      _sessionState.value = DetectorSessionState.Error(message)
    } else if (message == null && _sessionState.value is DetectorSessionState.Error) {
      _sessionState.value = DetectorSessionState.Idle
    }
  }

  fun shutdownIfNoServiceRunning(context: Context) {
    if (!_isBackgroundServiceRunning.value) {
      shutdown(context)
    }
  }

  fun shutdownIfNoUiAttached(context: Context) {
    if (!_isBackgroundServiceRunning.value && observedForegroundOwner == null && activeLifecycleOwner == null) {
      shutdown(context)
    }
  }

  fun shutdown(context: Context) {
    val appContext = context.applicationContext
    synchronized(initLock) {
      collectorJobs.forEach { it.cancel() }
      collectorJobs = emptyList()
      initialized.set(false)
    }
    scope.coroutineContext[Job]?.cancelChildren()
    _isBackgroundServiceRunning.value = false
    suppressForegroundRebind = false
    softPausedState = false
    isRecordingCustomState = false
    DeviceActionExecutor.setDragCancelledHandler(null)
    val executorToShutdown = cameraExecutor
    cameraExecutor = null
    unbindCamera(appContext) {
      executorToShutdown?.shutdown()
    }
    availabilityMonitor.unregister(appContext)
    sensorFusion = null
    cachedAppContext = null
  }

  @VisibleForTesting
  internal fun handleCameraStateForTest(
    context: Context,
    lifecycleOwner: LifecycleOwner,
    camState: CameraState,
  ) {
    activeLifecycleOwner = lifecycleOwner
    handleCameraStateChanged(context.applicationContext, lifecycleOwner, camState, bindGeneration)
  }

  @VisibleForTesting
  internal fun handleBindFailureForTest(
    context: Context,
    lifecycleOwner: LifecycleOwner,
    error: Exception,
    isRecovery: Boolean,
    wasYielded: Boolean,
  ) {
    activeLifecycleOwner = lifecycleOwner
    handleBindFailure(
      appContext = context.applicationContext,
      lifecycleOwner = lifecycleOwner,
      includePreview = includePreviewOnRebind,
      generation = bindGeneration,
      error = error,
      isRecovery = isRecovery,
      wasYielded = wasYielded,
      providerFuture = null,
    )
  }

  private fun ownerIsStarted(lifecycleOwner: LifecycleOwner): Boolean =
    lifecycleOwner.lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)

  @VisibleForTesting
  internal fun simulateBindInProgressForTest(
    owner: LifecycleOwner?,
    active: Boolean,
    inProgress: Boolean,
  ) {
    activeLifecycleOwner = owner
    _isDetectorActive.value = active
    bindInProgress = inProgress
    previewUseCase = null
  }

  @VisibleForTesting
  internal fun pendingPreviewAttachAfterBindForTest(): Boolean = pendingPreviewAttachAfterBind

  @VisibleForTesting
  internal fun hasPendingCameraRecoveryForTest(): Boolean = cameraRetryRunnable != null

  private fun resolveActionForGesture(gesture: GestureType): DeviceAction {
    val profile = activeAppProfile()
    val (enabled, action) = AppProfileMonitor.effectiveMapping(profile, gesture, currentMappings[gesture])
    return if (enabled) action else DeviceAction.NONE
  }

  private fun handleGestureDetection(context: Context, detection: RawGestureDetection) {
    val profile = activeAppProfile()
    val (enabled, action) =
      AppProfileMonitor.effectiveMapping(profile, detection.gesture, currentMappings[detection.gesture])
    if (!enabled || action == DeviceAction.NONE) return

    if (action == DeviceAction.TOGGLE_DETECTOR_PAUSE) {
      val paused = toggleUserSoftPause()
      DeviceActionExecutor.execute(
        context = context,
        gesture = detection.gesture,
        gestureLabel =
          if (paused) "${detection.gesture.displayName} (Pausado)"
          else "${detection.gesture.displayName} (Reactivado)",
        action = action,
        source = detection.source,
        confidence = detection.confidence,
        hapticEnabled = currentSettings.hapticFeedback,
        activeProfile = profile,
      )
      return
    }

    DeviceActionExecutor.execute(
      context = context,
      gesture = detection.gesture,
      gestureLabel = detection.gesture.displayName,
      action = action,
      source = detection.source,
      confidence = detection.confidence,
      hapticEnabled = currentSettings.hapticFeedback,
      activeProfile = profile,
    )
  }

  private fun handleCustomGestureDetection(
    context: Context,
    template: CustomGestureTemplate,
    confidence: Float,
  ) {
    val profile = activeAppProfile()
    if (!template.isEnabledForProfile(profile) || template.action == DeviceAction.NONE) return
    DeviceActionExecutor.execute(
      context = context,
      gesture = null,
      gestureLabel = "DTW: ${template.name}",
      action = template.action,
      source = DetectionSource.DTW_CUSTOM,
      confidence = confidence,
      hapticEnabled = currentSettings.hapticFeedback,
      activeProfile = profile,
    )
  }

  private fun detachCameraStateObserver() {
    val liveData = observedCameraState ?: return
    val observer = cameraStateObserver ?: return
    observedCameraState = null
    cameraStateObserver = null
    if (Looper.myLooper() == Looper.getMainLooper()) {
      runCatching { liveData.removeObserver(observer) }
    } else {
      mainHandler.post { runCatching { liveData.removeObserver(observer) } }
    }
  }

  private fun pulseWakeFeedback(context: Context) {
    if (!currentSettings.hapticFeedback) return
    val vibrator: Vibrator? =
      if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
        (context.getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as? VibratorManager)
          ?.defaultVibrator
      } else {
        @Suppress("DEPRECATION")
        context.getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator
      }
    if (vibrator?.hasVibrator() == true && Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
      runCatching {
        vibrator.vibrate(VibrationEffect.createWaveform(longArrayOf(0L, 35L, 50L, 45L), -1))
      }
    }
  }
}
