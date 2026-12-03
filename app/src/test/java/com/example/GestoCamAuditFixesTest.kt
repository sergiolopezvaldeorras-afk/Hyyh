package com.example

import android.Manifest
import android.content.Context
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.hasTestTag
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollToNode
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.LifecycleRegistry
import androidx.test.core.app.ApplicationProvider
import com.example.data.GesturePreferencesRepository
import com.example.model.AppProfile
import com.example.model.CalibrationSettings
import com.example.model.CustomGestureTemplate
import com.example.model.DeviceAction
import com.example.model.GestureMappingConfig
import com.example.model.GestureType
import com.example.model.NormalizedPoint
import com.example.model.NormalizedRect
import com.example.model.SpatioTemporalSample
import com.example.service.AppProfileMonitor
import com.example.service.DetectorCoordinator
import com.example.ui.screens.MappingsScreen
import com.example.ui.theme.GestoCamTheme
import com.example.vision.DtwGestureEngine
import com.example.vision.HandPoseAnalysis
import com.example.vision.HybridGestureAnalyzer
import com.example.vision.Landmark3D
import com.example.vision.LowLightController
import com.example.vision.MediaPipeFrameOutput
import com.example.vision.RawGestureDetection
import com.example.vision.SensorFusionMonitor
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
class GestoCamAuditFixesTest {

  @get:Rule
  val composeTestRule = createComposeRule()

  private fun createOwner(initialState: Lifecycle.State = Lifecycle.State.STARTED): LifecycleOwner =
    object : LifecycleOwner {
      val registry = LifecycleRegistry(this).apply { currentState = initialState }
      override val lifecycle: Lifecycle
        get() = registry
    }

  private fun mpFrame(
    tip: NormalizedPoint,
    wristRad: Float = 0f,
    pinchRatio: Float = 0.8f,
    z: Float = 0f,
    fingerCount: Int = 5,
  ): MediaPipeFrameOutput =
    MediaPipeFrameOutput(
      analysis =
        HandPoseAnalysis(
          points21 = List(21) { tip },
          landmarks3d = List(21) { Landmark3D(tip.x, tip.y, z) },
          worldLandmarks3d = List(21) { Landmark3D(tip.x, tip.y, z) },
          bounds = NormalizedRect(0.2f, 0.2f, 0.8f, 0.8f),
          primaryIndexTip = tip,
          pinchRatio = pinchRatio,
          isPinched = pinchRatio < 0.3f,
          fingerCount = fingerCount,
          staticPose = null,
          staticPoseLabel = null,
          wristAngleRad = wristRad,
          wristAngleDeg = Math.toDegrees(wristRad.toDouble()).toFloat(),
          avgZ = z,
          palmSpan = 0.2f,
        ),
      secondaryHandPoints = emptyList(),
      handsDetectedCount = 1,
      primaryHandSide = "Der.",
      stableStaticGesture = null,
      airPushDetected = false,
      bimanualGesture = null,
    )

  private fun createAnalyzer(
    context: Context,
    settingsProvider: () -> CalibrationSettings,
    customTemplatesProvider: () -> List<CustomGestureTemplate> = { emptyList() },
    actionForGestureProvider: (GestureType) -> DeviceAction = { DeviceAction.MEDIA_NEXT },
    onGestureDetected: (RawGestureDetection) -> Unit = {},
    onCustomGestureDetected: (CustomGestureTemplate, Float) -> Unit = { _, _ -> },
  ): HybridGestureAnalyzer =
    HybridGestureAnalyzer(
      context = context,
      sensorFusion = SensorFusionMonitor(context),
      lowLightController = LowLightController(),
      settingsProvider = settingsProvider,
      customTemplatesProvider = customTemplatesProvider,
      actionForGestureProvider = actionForGestureProvider,
      onTelemetry = {},
      onGestureDetected = onGestureDetected,
      onCustomGestureDetected = onCustomGestureDetected,
      onAnalogLevelChanged = { _, _ -> },
      onPointerTap = { _, _ -> },
      onLuminanceSampled = {},
      onRecordingPointsUpdated = { _, _ -> },
    )

  @Test
  fun `detector coordinator shutdown preserves auto start flag while explicit user stop persists`() {
    val context = ApplicationProvider.getApplicationContext<Context>()
    try {
      DetectorCoordinator.setUserStoppedDetector(false)
      DetectorCoordinator.shutdown(context)
      assertFalse(
        "Closing MainActivity without explicit user stop must NOT disable auto-start on reopen",
        DetectorCoordinator.userStoppedDetector.value,
      )

      DetectorCoordinator.setUserStoppedDetector(true)
      assertTrue(DetectorCoordinator.userStoppedDetector.value)
    } finally {
      DetectorCoordinator.setSuppressForegroundRebind(false)
      DetectorCoordinator.setUserStoppedDetector(true)
      DetectorCoordinator.shutdown(context)
    }
  }

  @Test
  fun `transient single frame miss preserves temporal classifier and skeleton for WAVE_SHAKE`() {
    val context = ApplicationProvider.getApplicationContext<Context>()
    val settings =
      CalibrationSettings(
        sensitivity = 0.7f,
        cooldownMs = 400,
        wakeGestureGuardEnabled = false,
        enableTemporalClassifier = true,
      )
    val detected = mutableListOf<RawGestureDetection>()
    val analyzer =
      createAnalyzer(
        context = context,
        settingsProvider = { settings },
        actionForGestureProvider = { gesture ->
          if (gesture == GestureType.WAVE_SHAKE) DeviceAction.MEDIA_PLAY_PAUSE else DeviceAction.NONE
        },
        onGestureDetected = { detected.add(it) },
      )

    try {
      // Oscillate Left -> Right -> (transient 1-frame miss) -> Left -> Right
      val waveXs = listOf(0.30f, 0.42f, 0.56f, 0.68f, 0.72f)
      var now = 1000L
      for (x in waveXs) {
        analyzer.handleMediaPipeOutputForTest(mpFrame(NormalizedPoint(x, 0.45f)), settings, nowMs = now)
        now += 45L
      }
      // Single dropped frame (45ms < 160ms grace window)
      analyzer.handleMediaPipeMissForTest(settings, nowMs = now)
      val duringBriefMiss = analyzer.telemetrySnapshotForTest(settings, nowMs = now)
      assertEquals(
        "Skeleton points must remain preserved across a single transient missed frame",
        21,
        duringBriefMiss.handPoints.size,
      )
      now += 45L

      val secondHalfXs = listOf(0.55f, 0.36f, 0.28f, 0.45f, 0.66f, 0.74f)
      for (x in secondHalfXs) {
        analyzer.handleMediaPipeOutputForTest(mpFrame(NormalizedPoint(x, 0.45f)), settings, nowMs = now)
        now += 45L
      }
      assertTrue(
        "WAVE_SHAKE should still complete despite a single transient miss frame; got=${detected.map { it.gesture }}",
        detected.any { it.gesture == GestureType.WAVE_SHAKE },
      )

      // Prolonged miss >= 160ms must clear skeleton & temporal state cleanly
      analyzer.handleMediaPipeMissForTest(settings, nowMs = now)
      analyzer.handleMediaPipeMissForTest(settings, nowMs = now + 220L)
      val afterProlongedMiss = analyzer.telemetrySnapshotForTest(settings, nowMs = now + 220L)
      assertTrue(
        "Prolonged miss >= 160ms must clear handPoints",
        afterProlongedMiss.handPoints.isEmpty(),
      )
      assertNull(afterProlongedMiss.temporalSequenceLabel)
    } finally {
      analyzer.close()
    }
  }

  @Test
  fun `dtw horizontal mirror alignment matches asymmetrical template when mirrorHorizontal toggles`() {
    // Asymmetrical "L" recorded with mirrorHorizontal = true (vertical stroke at left, turns right)
    val mirroredLSamples =
      listOf(
        SpatioTemporalSample(0.25f, 0.20f, z = 0f, pinchOpenness = 0.8f, wristAngleRad = 0.2f),
        SpatioTemporalSample(0.25f, 0.35f, z = 0f, pinchOpenness = 0.8f, wristAngleRad = 0.25f),
        SpatioTemporalSample(0.25f, 0.50f, z = 0f, pinchOpenness = 0.8f, wristAngleRad = 0.30f),
        SpatioTemporalSample(0.25f, 0.65f, z = 0f, pinchOpenness = 0.8f, wristAngleRad = 0.35f),
        SpatioTemporalSample(0.25f, 0.78f, z = 0f, pinchOpenness = 0.8f, wristAngleRad = 0.40f),
        SpatioTemporalSample(0.40f, 0.78f, z = 0f, pinchOpenness = 0.8f, wristAngleRad = 0.45f),
        SpatioTemporalSample(0.55f, 0.78f, z = 0f, pinchOpenness = 0.8f, wristAngleRad = 0.50f),
        SpatioTemporalSample(0.70f, 0.78f, z = 0f, pinchOpenness = 0.8f, wristAngleRad = 0.55f),
        SpatioTemporalSample(0.82f, 0.78f, z = 0f, pinchOpenness = 0.8f, wristAngleRad = 0.60f),
      )
    val template =
      CustomGestureTemplate(
        id = "asym_l",
        name = "L Asimetrica",
        points = DtwGestureEngine.normalizeAndResample(mirroredLSamples.map { NormalizedPoint(it.x, it.y) }),
        action = DeviceAction.GLOBAL_BACK,
        enabled = true,
        spatioTemporalSamples = DtwGestureEngine.normalizeSpatioTemporal(mirroredLSamples),
        recordedMirrored = true,
      )

    // When live mirrorHorizontal = false, incoming camera coords are flipped horizontally (1 - x, -wrist)
    val unmirroredLiveInput =
      mirroredLSamples.map { s ->
        s.copy(x = 1f - s.x, wristAngleRad = DtwGestureEngine.wrapAngleRad(-s.wristAngleRad))
      }

    val mismatched =
      DtwGestureEngine.matchSpatioTemporalTemplate(
        rawSamples = unmirroredLiveInput,
        templates = listOf(template),
        sensitivity = 0.7f,
        mirrorHorizontal = true,
      )
    assertNull("Horizontally inverted input must not falsely match when mirrorHorizontal matches", mismatched)

    val aligned =
      DtwGestureEngine.matchSpatioTemporalTemplate(
        rawSamples = unmirroredLiveInput,
        templates = listOf(template),
        sensitivity = 0.7f,
        mirrorHorizontal = false,
      )
    assertNotNull("Alignment must flip template horizontally when recordedMirrored != mirrorHorizontal", aligned)
    assertEquals("asym_l", aligned?.template?.id)
  }

  @Test
  fun `dtw articulation gate accepts depth or pinch strokes and prefix guard prevents hijack`() {
    val depthPinchGesture =
      (0 until 10).map { i ->
        val t = i / 9f
        SpatioTemporalSample(
          x = 0.30f + t * 0.25f,
          y = 0.50f,
          z = -0.02f - t * 0.08f,
          pinchOpenness = 0.9f - t * 0.6f,
          wristAngleRad = 0f,
          velocity = 0.4f,
        )
      }
    assertTrue(
      "Multi-channel depth+pinch stroke must pass articulation gate",
      DtwGestureEngine.hasArticulationSignal(depthPinchGesture),
    )

    // Build full circle 'O' (24+ points) and top-arc prefix 'C' (first 14 points of O)
    val fullCirclePoints =
      (0..24).map { idx ->
        val angle = (-PI / 2.0) + (idx / 24.0) * (2.0 * PI)
        NormalizedPoint(
          x = 0.5f + 0.24f * cos(angle).toFloat(),
          y = 0.5f + 0.24f * sin(angle).toFloat(),
        )
      }
    val halfArcPoints = fullCirclePoints.take(14)

    val arcTemplate =
      CustomGestureTemplate(
        id = "arc_c",
        name = "Arco C",
        points = DtwGestureEngine.normalizeAndResample(halfArcPoints),
        action = DeviceAction.GLOBAL_BACK,
        enabled = true,
        recordedMirrored = true,
      )
    val circleTemplate =
      CustomGestureTemplate(
        id = "circle_o",
        name = "Circulo O",
        points = DtwGestureEngine.normalizeAndResample(fullCirclePoints),
        action = DeviceAction.GLOBAL_HOME,
        enabled = true,
        recordedMirrored = true,
      )
    val templates = listOf(arcTemplate, circleTemplate)

    val partialCircleSamples =
      fullCirclePoints.take(15).map { SpatioTemporalSample(x = it.x, y = it.y, velocity = 0.5f) }
    assertTrue(
      "Drawing mid-circle should detect it is a prefix of 'circle_o' and defer early trigger of 'arc_c'",
      DtwGestureEngine.matchesPrefixOfAnotherTemplate(
        rawSamples = partialCircleSamples,
        excludeTemplateId = "arc_c",
        templates = templates,
        sensitivity = 0.7f,
        mirrorHorizontal = true,
      ),
    )

    // Verify full circle triggers "circle_o" instead of "arc_c"
    val fullMatch =
      DtwGestureEngine.matchSpatioTemporalTemplate(
        rawSamples = fullCirclePoints.map { SpatioTemporalSample(x = it.x, y = it.y, velocity = 0.5f) },
        templates = templates,
        sensitivity = 0.7f,
        mirrorHorizontal = true,
      )
    assertEquals("circle_o", fullMatch?.template?.id)
  }

  @Test
  fun `dtw trail prunes stale samples older than 2200ms`() {
    val context = ApplicationProvider.getApplicationContext<Context>()
    val lShape =
      listOf(
        NormalizedPoint(0.25f, 0.20f),
        NormalizedPoint(0.25f, 0.35f),
        NormalizedPoint(0.25f, 0.50f),
        NormalizedPoint(0.25f, 0.65f),
        NormalizedPoint(0.25f, 0.78f),
        NormalizedPoint(0.40f, 0.78f),
        NormalizedPoint(0.55f, 0.78f),
        NormalizedPoint(0.70f, 0.78f),
        NormalizedPoint(0.82f, 0.78f),
      )
    val lTemplate =
      CustomGestureTemplate(
        id = "l_prune",
        name = "L Prune",
        points = DtwGestureEngine.normalizeAndResample(lShape),
        action = DeviceAction.GLOBAL_HOME,
        enabled = true,
        recordedMirrored = true,
      )
    val settings = CalibrationSettings(wakeGestureGuardEnabled = false, dtwSensitivity = 0.75f)
    val customMatched = mutableListOf<String>()
    val analyzer =
      createAnalyzer(
        context = context,
        settingsProvider = { settings },
        customTemplatesProvider = { listOf(lTemplate) },
        actionForGestureProvider = { DeviceAction.NONE },
        onCustomGestureDetected = { tpl, _ -> customMatched.add(tpl.id) },
      )

    try {
      // Feed first 4 points at t = 1000..1150ms
      lShape.take(4).forEachIndexed { idx, p ->
        analyzer.handleMediaPipeOutputForTest(mpFrame(p), settings, nowMs = 1000L + idx * 50L)
      }
      assertEquals(4, analyzer.telemetrySnapshotForTest(settings, 1150L).activeTrail.size)

      // Advance clock by 2500ms (> DTW_MAX_TRAIL_AGE_MS = 2200ms) and feed remaining 5 points
      lShape.drop(4).forEachIndexed { idx, p ->
        analyzer.handleMediaPipeOutputForTest(mpFrame(p), settings, nowMs = 3650L + idx * 50L)
      }
      val trailAfterAge = analyzer.telemetrySnapshotForTest(settings, 3850L).activeTrail
      assertTrue(
        "Old samples > 2200ms must be pruned so stale + new half-strokes don't stitch together (size=${trailAfterAge.size})",
        trailAfterAge.size <= 5,
      )
      assertTrue("Stitched expired segments must not trigger false DTW match", customMatched.isEmpty())
    } finally {
      analyzer.close()
    }
  }

  @Test
  fun `action NONE clears profile overrides and custom template per-profile toggle filters correctly`() =
    runBlocking {
      val context = ApplicationProvider.getApplicationContext<Context>()
      val repo = GesturePreferencesRepository(context)
      repo.resetDefaults()

      // First simulate profile override for BLINK_WINK in READER, then set action = NONE
      repo.setGestureEnabled(GestureType.BLINK_WINK, true, AppProfile.READER)
      repo.updateMapping(GestureType.BLINK_WINK, DeviceAction.NONE)

      val mappings = repo.mappingsFlow.first().associateBy { it.gesture }
      val winkCfg = mappings[GestureType.BLINK_WINK]!!
      assertTrue(winkCfg.profileEnabledOverrides.isEmpty())

      val (effectiveInReader, actionInReader) =
        AppProfileMonitor.effectiveMapping(AppProfile.READER, GestureType.BLINK_WINK, winkCfg)
      assertFalse(
        "Explicitly setting action to NONE must disable gesture even in profiles that otherwise auto-enable it",
        effectiveInReader,
      )
      assertEquals(DeviceAction.NONE, actionInReader)

      // Custom template per-profile toggle
      val tpl =
        CustomGestureTemplate(
          id = "custom_prof_1",
          name = "Espiral",
          points = DtwGestureEngine.normalizeAndResample(
            listOf(
              NormalizedPoint(0.2f, 0.2f),
              NormalizedPoint(0.2f, 0.6f),
              NormalizedPoint(0.6f, 0.6f),
              NormalizedPoint(0.6f, 0.2f),
              NormalizedPoint(0.3f, 0.3f),
              NormalizedPoint(0.3f, 0.5f),
            )
          ),
          action = DeviceAction.MEDIA_PLAY_PAUSE,
          enabled = true,
        )
      assertTrue(repo.saveCustomTemplate(tpl))
      repo.toggleCustomTemplateForProfile("custom_prof_1", AppProfile.MUSIC, false)

      val saved = repo.customTemplatesFlow.first().first { it.id == "custom_prof_1" }
      assertFalse(saved.isEnabledForProfile(AppProfile.MUSIC))
      assertTrue(saved.isEnabledForProfile(AppProfile.GENERAL))
      assertTrue(saved.isEnabledForProfile(AppProfile.READER))
      repo.resetDefaults()
    }

  @Test
  fun `compose UI verifies per-profile custom template chip and clarified action picker banner`() {
    val samplePoints =
      DtwGestureEngine.normalizeAndResample(
        listOf(
          NormalizedPoint(0.2f, 0.2f),
          NormalizedPoint(0.2f, 0.6f),
          NormalizedPoint(0.6f, 0.6f),
          NormalizedPoint(0.6f, 0.2f),
          NormalizedPoint(0.3f, 0.3f),
          NormalizedPoint(0.3f, 0.5f),
        )
      )
    val customTpl =
      CustomGestureTemplate(
        id = "tpl_1",
        name = "Circulo Lectura",
        points = samplePoints,
        action = DeviceAction.GLOBAL_BACK,
        enabled = true,
      )
    val mappings =
      listOf(
        GestureMappingConfig(
          gesture = GestureType.BLINK_WINK,
          action = DeviceAction.MEDIA_NEXT,
          enabled = false,
        )
      )
    var toggledArgs: Triple<String, AppProfile, Boolean>? = null

    composeTestRule.setContent {
      GestoCamTheme(darkTheme = true) {
        MappingsScreen(
          mappings = mappings,
          customTemplates = listOf(customTpl),
          activeProfile = AppProfile.READER,
          autoSwitchProfiles = false,
          manualProfile = AppProfile.READER,
          isDetectorActive = false,
          isRecordingCustom = false,
          liveRecordingTrail = emptyList(),
          isAccessibilityEnabled = true,
          mirrorHorizontal = true,
          onSelectAction = { _, _ -> },
          onToggleGesture = { _, _, _ -> },
          onUpdateProfileSettings = { _, _ -> },
          onStartRecording = {},
          onStopRecording = { emptyList() },
          onSaveCustomTemplate = { _, _, _, _, _ -> true },
          onToggleCustomTemplate = { _, _ -> },
          onToggleCustomTemplateForProfile = { id, profile, enabled ->
            toggledArgs = Triple(id, profile, enabled)
          },
          onDeleteCustomTemplate = {},
        )
      }
    }
    composeTestRule.waitForIdle()

    // Scroll to and tap the per-profile FilterChip on the custom template card
    composeTestRule
      .onNodeWithTag("mappings_list")
      .performScrollToNode(hasTestTag("custom_profile_chip_tpl_1"))
    composeTestRule
      .onNodeWithTag("custom_profile_chip_tpl_1")
      .assertIsDisplayed()
      .performClick()
    composeTestRule.waitForIdle()

    assertEquals(Triple("tpl_1", AppProfile.READER, false), toggledArgs)

    // Scroll to and tap the BLINK_WINK mapping card to verify the clarified profile banner
    composeTestRule
      .onNodeWithTag("mappings_list")
      .performScrollToNode(hasTestTag("mapping_card_blink_wink"))
    composeTestRule
      .onNodeWithTag("mapping_card_blink_wink")
      .performClick()
    composeTestRule.waitForIdle()

    composeTestRule
      .onNodeWithText("Acción base para «Guiño Sostenido»")
      .assertIsDisplayed()
    composeTestRule
      .onNodeWithText(
        "Editando acción base para perfil General. Mientras «${AppProfile.READER.shortLabel}» esté activo usará «${DeviceAction.TOUCH_SCROLL_DOWN.displayName}» automáticamente (elegir «Sin acción» desactiva este gesto en todos los perfiles)."
      )
      .assertIsDisplayed()
  }
}
