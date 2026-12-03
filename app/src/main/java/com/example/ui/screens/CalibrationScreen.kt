package com.example.ui.screens

import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.AutoAwesome
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.CloudDownload
import androidx.compose.material.icons.rounded.DeleteOutline
import androidx.compose.material.icons.rounded.DeleteSweep
import androidx.compose.material.icons.rounded.FolderOpen
import androidx.compose.material.icons.rounded.Gesture
import androidx.compose.material.icons.rounded.History
import androidx.compose.material.icons.rounded.RestartAlt
import androidx.compose.material.icons.rounded.Tune
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.RangeSlider
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.unit.dp
import com.example.model.AnalysisFpsMode
import com.example.model.CalibrationSettings
import com.example.model.GestureEvent
import com.example.ui.components.icon
import com.example.ui.theme.LocalGestoColors
import com.example.vision.HandModelState
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlinx.coroutines.delay

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun CalibrationScreen(
  calibration: CalibrationSettings,
  recentEvents: List<GestureEvent>,
  handModelState: HandModelState,
  onDownloadHandModel: () -> Unit,
  onImportHandModel: (Uri) -> Unit,
  onDeleteHandModel: () -> Unit,
  onUpdateSensitivity: (Float) -> Unit,
  onUpdateDtwSensitivity: (Float) -> Unit,
  onUpdateCooldownMs: (Int) -> Unit,
  onUpdateHoldDurationMs: (Int) -> Unit,
  onUpdateMirror: (Boolean) -> Unit,
  onUpdateHaptic: (Boolean) -> Unit,
  onUpdateFpsMode: (AnalysisFpsMode) -> Unit,
  onUpdateEngines: (
    mediaPipe: Boolean?,
    pose: Boolean?,
    face: Boolean?,
    optical: Boolean?,
    yuvSeg: Boolean?,
    kalmanRoi: Boolean?,
  ) -> Unit,
  onUpdateAdvancedFlags: (
    adaptiveWatchdog: Boolean?,
    imuCompensation: Boolean?,
    wakeGuard: Boolean?,
    adaptiveLowLight: Boolean?,
    temporalClassifier: Boolean?,
    bimanualGestures: Boolean?,
  ) -> Unit,
  onUpdateAnalogRange: (Float, Float) -> Unit,
  onResetDefaults: () -> Unit,
  onClearHistory: () -> Unit,
  modifier: Modifier = Modifier,
) {
  val currentLocale = Locale.getDefault()
  val timeFormat = remember(currentLocale) { SimpleDateFormat("HH:mm:ss", currentLocale) }
  val importLauncher =
    rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
      if (uri != null) onImportHandModel(uri)
    }

  Box(modifier = modifier.fillMaxSize(), contentAlignment = Alignment.TopCenter) {
    LazyColumn(
      modifier = Modifier.fillMaxWidth().widthIn(max = 640.dp),
      contentPadding = PaddingValues(horizontal = 16.dp, vertical = 14.dp),
      verticalArrangement = Arrangement.spacedBy(14.dp),
    ) {
      item(key = "header_calibration") {
        Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
          Text(text = "Calibración e Historial", style = MaterialTheme.typography.headlineMedium)
          Text(
            text = "Configura el motor neural 21P, ROI Kalman, máscara YUV y trazos multi-canal.",
            style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
          )
        }
      }

      item(key = "neural_21p_card") {
        NeuralHandModelCard(
          state = handModelState,
          onDownload = onDownloadHandModel,
          onImport = { importLauncher.launch(arrayOf("*/*")) },
          onDelete = onDeleteHandModel,
        )
      }

      item(key = "sliders_card") {
        Card(
          colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
          shape = RoundedCornerShape(20.dp),
          border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline),
        ) {
          Column(
            modifier = Modifier.fillMaxWidth().padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp),
          ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
              Icon(
                imageVector = Icons.Rounded.Tune,
                contentDescription = null,
                tint = MaterialTheme.colorScheme.primary,
                modifier = Modifier.size(20.dp),
              )
              Spacer(modifier = Modifier.width(8.dp))
              Text("Parámetros del Sensor", style = MaterialTheme.typography.titleMedium)
            }

            var activeSlider by remember { mutableStateOf<String?>(null) }
            var dirtySliders by remember { mutableStateOf(emptySet<String>()) }
            var resetGeneration by remember { mutableIntStateOf(0) }

            var draftSensitivity by remember { mutableFloatStateOf(calibration.sensitivity) }
            LaunchedEffect(calibration.sensitivity, activeSlider, resetGeneration) {
              if ("sensitivity" !in dirtySliders) {
                draftSensitivity = calibration.sensitivity
              } else if (
                activeSlider != "sensitivity" &&
                  kotlin.math.abs(draftSensitivity - calibration.sensitivity) <= 0.002f
              ) {
                dirtySliders = dirtySliders - "sensitivity"
              }
            }
            LaunchedEffect(draftSensitivity, activeSlider, resetGeneration) {
              if ("sensitivity" in dirtySliders) {
                if (activeSlider == "sensitivity") {
                  delay(220L)
                  if (
                    "sensitivity" in dirtySliders &&
                      kotlin.math.abs(draftSensitivity - calibration.sensitivity) > 0.001f
                  ) {
                    onUpdateSensitivity(draftSensitivity)
                  }
                } else {
                  delay(350L)
                  if ("sensitivity" in dirtySliders) {
                    dirtySliders = dirtySliders - "sensitivity"
                    if (kotlin.math.abs(draftSensitivity - calibration.sensitivity) > 0.001f) {
                      onUpdateSensitivity(draftSensitivity)
                    }
                  }
                }
              }
            }
            Column {
              Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
              ) {
                Text("Sensibilidad de movimiento", style = MaterialTheme.typography.titleSmall)
                Text(
                  text = "${(draftSensitivity * 100).toInt()}%",
                  style = MaterialTheme.typography.labelMedium,
                  color = MaterialTheme.colorScheme.primary,
                )
              }
              Slider(
                value = draftSensitivity,
                onValueChange = {
                  activeSlider = "sensitivity"
                  dirtySliders = dirtySliders + "sensitivity"
                  draftSensitivity = it
                },
                onValueChangeFinished = {
                  activeSlider = null
                  dirtySliders = dirtySliders + "sensitivity"
                  onUpdateSensitivity(draftSensitivity)
                },
                valueRange = 0.2f..1.0f,
                modifier = Modifier.testTag("slider_sensitivity"),
              )
            }

            var draftDtwSensitivity by remember { mutableFloatStateOf(calibration.dtwSensitivity) }
            LaunchedEffect(calibration.dtwSensitivity, activeSlider, resetGeneration) {
              if ("dtw" !in dirtySliders) {
                draftDtwSensitivity = calibration.dtwSensitivity
              } else if (
                activeSlider != "dtw" &&
                  kotlin.math.abs(draftDtwSensitivity - calibration.dtwSensitivity) <= 0.002f
              ) {
                dirtySliders = dirtySliders - "dtw"
              }
            }
            LaunchedEffect(draftDtwSensitivity, activeSlider, resetGeneration) {
              if ("dtw" in dirtySliders) {
                if (activeSlider == "dtw") {
                  delay(220L)
                  if (
                    "dtw" in dirtySliders &&
                      kotlin.math.abs(draftDtwSensitivity - calibration.dtwSensitivity) > 0.001f
                  ) {
                    onUpdateDtwSensitivity(draftDtwSensitivity)
                  }
                } else {
                  delay(350L)
                  if ("dtw" in dirtySliders) {
                    dirtySliders = dirtySliders - "dtw"
                    if (kotlin.math.abs(draftDtwSensitivity - calibration.dtwSensitivity) > 0.001f) {
                      onUpdateDtwSensitivity(draftDtwSensitivity)
                    }
                  }
                }
              }
            }
            Column {
              Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
              ) {
                Text("Tolerancia de trazos DTW", style = MaterialTheme.typography.titleSmall)
                Text(
                  text = "${(draftDtwSensitivity * 100).toInt()}%",
                  style = MaterialTheme.typography.labelMedium,
                  color = MaterialTheme.colorScheme.primary,
                )
              }
              Slider(
                value = draftDtwSensitivity,
                onValueChange = {
                  activeSlider = "dtw"
                  dirtySliders = dirtySliders + "dtw"
                  draftDtwSensitivity = it
                },
                onValueChangeFinished = {
                  activeSlider = null
                  dirtySliders = dirtySliders + "dtw"
                  onUpdateDtwSensitivity(draftDtwSensitivity)
                },
                valueRange = 0.25f..1.0f,
                modifier = Modifier.testTag("slider_dtw_sensitivity"),
              )
            }

            var draftCooldownMs by remember { mutableFloatStateOf(calibration.cooldownMs.toFloat()) }
            LaunchedEffect(calibration.cooldownMs, activeSlider, resetGeneration) {
              if ("cooldown" !in dirtySliders) {
                draftCooldownMs = calibration.cooldownMs.toFloat()
              } else if (
                activeSlider != "cooldown" &&
                  draftCooldownMs.toInt() == calibration.cooldownMs
              ) {
                dirtySliders = dirtySliders - "cooldown"
              }
            }
            LaunchedEffect(draftCooldownMs, activeSlider, resetGeneration) {
              if ("cooldown" in dirtySliders) {
                val nextCooldown = draftCooldownMs.toInt()
                if (activeSlider == "cooldown") {
                  delay(220L)
                  if ("cooldown" in dirtySliders && nextCooldown != calibration.cooldownMs) {
                    onUpdateCooldownMs(nextCooldown)
                  }
                } else {
                  delay(350L)
                  if ("cooldown" in dirtySliders) {
                    dirtySliders = dirtySliders - "cooldown"
                    if (nextCooldown != calibration.cooldownMs) {
                      onUpdateCooldownMs(nextCooldown)
                    }
                  }
                }
              }
            }
            Column {
              Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
              ) {
                Text("Pausa entre gestos (Cooldown)", style = MaterialTheme.typography.titleSmall)
                Text(
                  text = "${draftCooldownMs.toInt()} ms",
                  style = MaterialTheme.typography.labelMedium,
                  color = MaterialTheme.colorScheme.primary,
                )
              }
              Slider(
                value = draftCooldownMs,
                onValueChange = {
                  activeSlider = "cooldown"
                  dirtySliders = dirtySliders + "cooldown"
                  draftCooldownMs = it
                },
                onValueChangeFinished = {
                  activeSlider = null
                  dirtySliders = dirtySliders + "cooldown"
                  onUpdateCooldownMs(draftCooldownMs.toInt())
                },
                valueRange = 400f..1800f,
                modifier = Modifier.testTag("slider_cooldown"),
              )
            }

            var draftHoldMs by remember { mutableFloatStateOf(calibration.holdDurationMs.toFloat()) }
            LaunchedEffect(calibration.holdDurationMs, activeSlider, resetGeneration) {
              if ("hold" !in dirtySliders) {
                draftHoldMs = calibration.holdDurationMs.toFloat()
              } else if (
                activeSlider != "hold" &&
                  draftHoldMs.toInt() == calibration.holdDurationMs
              ) {
                dirtySliders = dirtySliders - "hold"
              }
            }
            LaunchedEffect(draftHoldMs, activeSlider, resetGeneration) {
              if ("hold" in dirtySliders) {
                val nextHold = draftHoldMs.toInt()
                if (activeSlider == "hold") {
                  delay(220L)
                  if ("hold" in dirtySliders && nextHold != calibration.holdDurationMs) {
                    onUpdateHoldDurationMs(nextHold)
                  }
                } else {
                  delay(350L)
                  if ("hold" in dirtySliders) {
                    dirtySliders = dirtySliders - "hold"
                    if (nextHold != calibration.holdDurationMs) {
                      onUpdateHoldDurationMs(nextHold)
                    }
                  }
                }
              }
            }
            Column {
              Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
              ) {
                Text("Tiempo de «Palma Quieta»", style = MaterialTheme.typography.titleSmall)
                Text(
                  text = "${draftHoldMs.toInt()} ms",
                  style = MaterialTheme.typography.labelMedium,
                  color = MaterialTheme.colorScheme.primary,
                )
              }
              Slider(
                value = draftHoldMs,
                onValueChange = {
                  activeSlider = "hold"
                  dirtySliders = dirtySliders + "hold"
                  draftHoldMs = it
                },
                onValueChangeFinished = {
                  activeSlider = null
                  dirtySliders = dirtySliders + "hold"
                  onUpdateHoldDurationMs(draftHoldMs.toInt())
                },
                valueRange = 350f..1300f,
                modifier = Modifier.testTag("slider_hold_duration"),
              )
            }

            var draftAnalogRange by remember {
              mutableStateOf(calibration.analogMinY..calibration.analogMaxY)
            }
            LaunchedEffect(calibration.analogMinY, calibration.analogMaxY, activeSlider, resetGeneration) {
              if ("analogRange" !in dirtySliders) {
                draftAnalogRange = calibration.analogMinY..calibration.analogMaxY
              } else if (
                activeSlider != "analogRange" &&
                  kotlin.math.abs(draftAnalogRange.start - calibration.analogMinY) <= 0.002f &&
                  kotlin.math.abs(draftAnalogRange.endInclusive - calibration.analogMaxY) <= 0.002f
              ) {
                dirtySliders = dirtySliders - "analogRange"
              }
            }
            LaunchedEffect(draftAnalogRange, activeSlider, resetGeneration) {
              if ("analogRange" in dirtySliders) {
                val rangeDirty =
                  kotlin.math.abs(draftAnalogRange.start - calibration.analogMinY) > 0.001f ||
                    kotlin.math.abs(draftAnalogRange.endInclusive - calibration.analogMaxY) > 0.001f
                if (activeSlider == "analogRange") {
                  delay(220L)
                  if ("analogRange" in dirtySliders && rangeDirty) {
                    onUpdateAnalogRange(draftAnalogRange.start, draftAnalogRange.endInclusive)
                  }
                } else {
                  delay(350L)
                  if ("analogRange" in dirtySliders) {
                    dirtySliders = dirtySliders - "analogRange"
                    if (rangeDirty) {
                      onUpdateAnalogRange(draftAnalogRange.start, draftAnalogRange.endInclusive)
                    }
                  }
                }
              }
            }
            val latestCalibration by rememberUpdatedState(calibration)
            val latestDirtySliders by rememberUpdatedState(dirtySliders)
            val latestDraftSensitivity by rememberUpdatedState(draftSensitivity)
            val latestDraftDtwSensitivity by rememberUpdatedState(draftDtwSensitivity)
            val latestDraftCooldownMs by rememberUpdatedState(draftCooldownMs)
            val latestDraftHoldMs by rememberUpdatedState(draftHoldMs)
            val latestDraftAnalogRange by rememberUpdatedState(draftAnalogRange)
            val latestUpdateSens by rememberUpdatedState(onUpdateSensitivity)
            val latestUpdateDtwSens by rememberUpdatedState(onUpdateDtwSensitivity)
            val latestUpdateCooldown by rememberUpdatedState(onUpdateCooldownMs)
            val latestUpdateHold by rememberUpdatedState(onUpdateHoldDurationMs)
            val latestUpdateAnalogRange by rememberUpdatedState(onUpdateAnalogRange)
            DisposableEffect(Unit) {
              onDispose {
                if (
                  "sensitivity" in latestDirtySliders &&
                    kotlin.math.abs(latestDraftSensitivity - latestCalibration.sensitivity) > 0.001f
                ) {
                  latestUpdateSens(latestDraftSensitivity)
                }
                if (
                  "dtw" in latestDirtySliders &&
                    kotlin.math.abs(latestDraftDtwSensitivity - latestCalibration.dtwSensitivity) > 0.001f
                ) {
                  latestUpdateDtwSens(latestDraftDtwSensitivity)
                }
                val cd = latestDraftCooldownMs.toInt()
                if ("cooldown" in latestDirtySliders && cd != latestCalibration.cooldownMs) {
                  latestUpdateCooldown(cd)
                }
                val hd = latestDraftHoldMs.toInt()
                if ("hold" in latestDirtySliders && hd != latestCalibration.holdDurationMs) {
                  latestUpdateHold(hd)
                }
                if (
                  "analogRange" in latestDirtySliders &&
                    (kotlin.math.abs(latestDraftAnalogRange.start - latestCalibration.analogMinY) > 0.001f ||
                      kotlin.math.abs(latestDraftAnalogRange.endInclusive - latestCalibration.analogMaxY) > 0.001f)
                ) {
                  latestUpdateAnalogRange(
                    latestDraftAnalogRange.start,
                    latestDraftAnalogRange.endInclusive,
                  )
                }
              }
            }
            Column {
              val topPct = (draftAnalogRange.start * 100).toInt()
              val bottomPct = (draftAnalogRange.endInclusive * 100).toInt()
              Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
              ) {
                Text("Zona vertical Analógica (100% ↔ 0%)", style = MaterialTheme.typography.titleSmall)
                Text(
                  text = "$topPct% – $bottomPct%",
                  style = MaterialTheme.typography.labelMedium,
                  color = MaterialTheme.colorScheme.primary,
                )
              }
              RangeSlider(
                value = draftAnalogRange,
                onValueChange = { range ->
                  activeSlider = "analogRange"
                  dirtySliders = dirtySliders + "analogRange"
                  val minY = range.start.coerceIn(0.05f, 0.55f)
                  val maxY = range.endInclusive.coerceIn(minY + 0.18f, 0.95f)
                  draftAnalogRange = minY..maxY
                },
                onValueChangeFinished = {
                  activeSlider = null
                  dirtySliders = dirtySliders + "analogRange"
                  onUpdateAnalogRange(draftAnalogRange.start, draftAnalogRange.endInclusive)
                },
                valueRange = 0.05f..0.95f,
                modifier = Modifier.testTag("slider_analog_y_range"),
              )
              Text(
                text = "Ajusta la altura superior (máximo) e inferior (mínimo) del control de volumen/brillo.",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
              )
            }

            HorizontalDivider(color = MaterialTheme.colorScheme.outline.copy(alpha = 0.5f))

            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
              Text("Velocidad de muestreo", style = MaterialTheme.typography.titleSmall)
              FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                AnalysisFpsMode.entries.forEach { mode ->
                  FilterChip(
                    selected = calibration.fpsMode == mode,
                    onClick = { onUpdateFpsMode(mode) },
                    label = { Text(mode.label, style = MaterialTheme.typography.labelSmall) },
                    modifier = Modifier.testTag("fps_mode_${mode.name.lowercase()}"),
                  )
                }
              }
            }

            HorizontalDivider(color = MaterialTheme.colorScheme.outline.copy(alpha = 0.5f))

            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
              Text("Motores de detección activos", style = MaterialTheme.typography.titleSmall)
              FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                FilterChip(
                  selected = calibration.enableMediaPipeEngine,
                  onClick = {
                    onUpdateEngines(!calibration.enableMediaPipeEngine, null, null, null, null, null)
                  },
                  label = { Text("MediaPipe 21P") },
                  modifier = Modifier.testTag("engine_mediapipe_chip"),
                )
                FilterChip(
                  selected = calibration.enablePoseEngine,
                  onClick = {
                    onUpdateEngines(null, !calibration.enablePoseEngine, null, null, null, null)
                  },
                  label = { Text("Pose Fallback") },
                  modifier = Modifier.testTag("engine_pose_chip"),
                )
                FilterChip(
                  selected = calibration.enableOpticalEngine,
                  onClick = {
                    onUpdateEngines(null, null, null, !calibration.enableOpticalEngine, null, null)
                  },
                  label = { Text("Flujo Óptico") },
                  modifier = Modifier.testTag("engine_optical_chip"),
                )
                FilterChip(
                  selected = calibration.enableFaceEngine,
                  onClick = {
                    onUpdateEngines(null, null, !calibration.enableFaceEngine, null, null, null)
                  },
                  label = { Text("Rostro y Guiños") },
                  modifier = Modifier.testTag("engine_face_chip"),
                )
              }
            }

            HorizontalDivider(color = MaterialTheme.colorScheme.outline.copy(alpha = 0.5f))

            SettingToggleRow(
              title = "Espejo horizontal (cámara frontal)",
              subtitle = "Alinea izquierda/derecha tal como ves tu reflejo.",
              checked = calibration.mirrorHorizontal,
              onCheckedChange = onUpdateMirror,
              tag = "switch_mirror",
            )

            SettingToggleRow(
              title = "Vibración háptica al detectar",
              subtitle = "Confirma cada gesto reconocido con un pulso breve.",
              checked = calibration.hapticFeedback,
              onCheckedChange = onUpdateHaptic,
              tag = "switch_haptic",
            )

            HorizontalDivider(color = MaterialTheme.colorScheme.outline.copy(alpha = 0.5f))

            Text("Mecanismo Avanzado del Detector", style = MaterialTheme.typography.titleSmall)

            SettingToggleRow(
              title = "ROI Predictivo (Filtro Kalman 2D)",
              subtitle = "Predice la zona exacta de la mano y hace recorte zoom para mayor alcance.",
              checked = calibration.enableKalmanRoi,
              onCheckedChange = { onUpdateEngines(null, null, null, null, null, it) },
              tag = "switch_kalman_roi",
            )

            SettingToggleRow(
              title = "Máscara YUV (Y+Cb+Cr) + Fondo",
              subtitle = "Aísla piel y mano frente a cambios de luz o personas caminando detrás.",
              checked = calibration.enableYuvSegmentation,
              onCheckedChange = { onUpdateEngines(null, null, null, null, it, null) },
              tag = "switch_yuv_segmentation",
            )

            SettingToggleRow(
              title = "Exposición adaptativa (Camera2Interop)",
              subtitle = "Compensa EV y Low-Light Boost en entornos con poca luz.",
              checked = calibration.adaptiveLowLightEnabled,
              onCheckedChange = { onUpdateAdvancedFlags(null, null, null, it, null, null) },
              tag = "switch_adaptive_low_light",
            )

            SettingToggleRow(
              title = "Clasificador Temporal 3D (Agitar Mano)",
              subtitle = "Detecta secuencias oscilatorias multi-giro rechazando ruido casual.",
              checked = calibration.enableTemporalClassifier,
              onCheckedChange = { onUpdateAdvancedFlags(null, null, null, null, it, null) },
              tag = "switch_temporal_classifier",
            )

            SettingToggleRow(
              title = "Gestos Bimanuales (2 Manos)",
              subtitle = "Separa o junta ambas manos para volumen o zoom rápido.",
              checked = calibration.enableBimanualGestures,
              onCheckedChange = { onUpdateAdvancedFlags(null, null, null, null, null, it) },
              tag = "switch_bimanual_gestures",
            )

            SettingToggleRow(
              title = "Ahorro inteligente (Modo Vigía)",
              subtitle = "Escala a ~4 FPS sin ML si no hay actividad y despierta al detectar movimiento.",
              checked = calibration.adaptivePowerWatchdog,
              onCheckedChange = { onUpdateAdvancedFlags(it, null, null, null, null, null) },
              tag = "switch_adaptive_watchdog",
            )

            SettingToggleRow(
              title = "Compensación IMU (Giroscopio)",
              subtitle = "Suprime falsos gestos ópticos al girar o mover el móvil en la mano.",
              checked = calibration.imuCompensationEnabled,
              onCheckedChange = { onUpdateAdvancedFlags(null, it, null, null, null, null) },
              tag = "switch_imu_compensation",
            )

            SettingToggleRow(
              title = "Modo Seguro (Gesto Llave)",
              subtitle = "Requiere «Palma Quieta» para abrir una ventana activa de 8.5 s anti-accidentes.",
              checked = calibration.wakeGestureGuardEnabled,
              onCheckedChange = { onUpdateAdvancedFlags(null, null, it, null, null, null) },
              tag = "switch_wake_guard",
            )

            OutlinedButton(
              onClick = {
                val defaults = CalibrationSettings()
                activeSlider = null
                dirtySliders = emptySet()
                resetGeneration++
                draftSensitivity = defaults.sensitivity
                draftDtwSensitivity = defaults.dtwSensitivity
                draftCooldownMs = defaults.cooldownMs.toFloat()
                draftHoldMs = defaults.holdDurationMs.toFloat()
                draftAnalogRange = defaults.analogMinY..defaults.analogMaxY
                onResetDefaults()
              },
              modifier = Modifier.fillMaxWidth().testTag("reset_defaults_button"),
              shape = RoundedCornerShape(14.dp),
            ) {
              Icon(
                imageVector = Icons.Rounded.RestartAlt,
                contentDescription = null,
                modifier = Modifier.size(18.dp),
              )
              Spacer(modifier = Modifier.width(8.dp))
              Text("Restablecer valores por defecto")
            }
          }
        }
      }

      item(key = "history_header") {
        Row(
          modifier = Modifier.fillMaxWidth().padding(top = 4.dp),
          horizontalArrangement = Arrangement.SpaceBetween,
          verticalAlignment = Alignment.CenterVertically,
        ) {
          Row(verticalAlignment = Alignment.CenterVertically) {
            Icon(
              imageVector = Icons.Rounded.History,
              contentDescription = null,
              tint = MaterialTheme.colorScheme.primary,
              modifier = Modifier.size(20.dp),
            )
            Spacer(modifier = Modifier.width(8.dp))
            Text("Historial Reciente", style = MaterialTheme.typography.titleMedium)
          }
          if (recentEvents.isNotEmpty()) {
            TextButton(
              onClick = onClearHistory,
              modifier = Modifier.testTag("clear_history_button"),
            ) {
              Icon(
                imageVector = Icons.Rounded.DeleteSweep,
                contentDescription = null,
                modifier = Modifier.size(16.dp),
              )
              Spacer(modifier = Modifier.width(4.dp))
              Text("Limpiar")
            }
          }
        }
      }

      if (recentEvents.isEmpty()) {
        item(key = "empty_history") {
          Surface(
            color = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.55f),
            shape = RoundedCornerShape(18.dp),
          ) {
            Column(
              modifier = Modifier.fillMaxWidth().padding(24.dp),
              horizontalAlignment = Alignment.CenterHorizontally,
              verticalArrangement = Arrangement.spacedBy(6.dp),
            ) {
              Icon(
                imageVector = Icons.Rounded.History,
                contentDescription = null,
                tint = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.size(32.dp),
              )
              Text(text = "Sin gestos registrados aún", style = MaterialTheme.typography.titleSmall)
              Text(
                text =
                  "Activa el detector en la pestaña principal y mueve tu mano frente a la cámara frontal.",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
              )
            }
          }
        }
      } else {
        items(items = recentEvents, key = { it.id }) { event ->
          val gestoColors = LocalGestoColors.current
          Surface(
            color = MaterialTheme.colorScheme.surface,
            shape = RoundedCornerShape(16.dp),
            border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline.copy(alpha = 0.6f)),
          ) {
            Row(
              modifier = Modifier.fillMaxWidth().padding(12.dp),
              verticalAlignment = Alignment.CenterVertically,
            ) {
              Box(
                modifier =
                  Modifier.size(38.dp)
                    .clip(CircleShape)
                    .background(MaterialTheme.colorScheme.primaryContainer),
                contentAlignment = Alignment.Center,
              ) {
                Icon(
                  imageVector = event.gestureType?.icon() ?: Icons.Rounded.Gesture,
                  contentDescription = null,
                  tint = MaterialTheme.colorScheme.primary,
                  modifier = Modifier.size(20.dp),
                )
              }
              Spacer(modifier = Modifier.width(12.dp))
              Column(modifier = Modifier.weight(1f)) {
                Text(
                  text = "${event.gestureLabel} → ${event.action.displayName}",
                  style = MaterialTheme.typography.titleSmall,
                )
                Text(
                  text =
                    "${event.source.label} • ${event.activeProfile.shortLabel} • ${event.statusMessage}",
                  style = MaterialTheme.typography.bodySmall,
                  color =
                    if (event.executedGlobally) gestoColors.signalGreen
                    else MaterialTheme.colorScheme.onSurfaceVariant,
                )
              }
              Spacer(modifier = Modifier.width(8.dp))
              Text(
                text = timeFormat.format(Date(event.timestampMs)),
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
              )
            }
          }
        }
      }

      item(key = "bottom_spacer_cal") { Spacer(modifier = Modifier.height(12.dp)) }
    }
  }
}

@Composable
private fun SettingToggleRow(
  title: String,
  subtitle: String,
  checked: Boolean,
  onCheckedChange: (Boolean) -> Unit,
  tag: String,
) {
  Row(modifier = Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
    Column(modifier = Modifier.weight(1f)) {
      Text(text = title, style = MaterialTheme.typography.titleSmall)
      Text(
        text = subtitle,
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
      )
    }
    Spacer(modifier = Modifier.width(10.dp))
    Switch(checked = checked, onCheckedChange = onCheckedChange, modifier = Modifier.testTag(tag))
  }
}

@Composable
private fun NeuralHandModelCard(
  state: HandModelState,
  onDownload: () -> Unit,
  onImport: () -> Unit,
  onDelete: () -> Unit,
) {
  val gestoColors = LocalGestoColors.current
  val isReady = state is HandModelState.Ready
  Card(
    colors =
      CardDefaults.cardColors(
        containerColor =
          if (isReady) gestoColors.signalGreenContainer.copy(alpha = 0.4f)
          else MaterialTheme.colorScheme.surface
      ),
    shape = RoundedCornerShape(20.dp),
    border =
      BorderStroke(
        1.dp,
        if (isReady) gestoColors.signalGreen.copy(alpha = 0.6f)
        else MaterialTheme.colorScheme.primary.copy(alpha = 0.45f),
      ),
  ) {
    Column(
      modifier = Modifier.fillMaxWidth().padding(16.dp),
      verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
      Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
      ) {
        Icon(
          imageVector = if (isReady) Icons.Rounded.CheckCircle else Icons.Rounded.AutoAwesome,
          contentDescription = null,
          tint = if (isReady) gestoColors.signalGreen else MaterialTheme.colorScheme.primary,
          modifier = Modifier.size(22.dp),
        )
        Spacer(modifier = Modifier.width(10.dp))
        Column(modifier = Modifier.weight(1f)) {
          Text(
            text = "Motor Neural 21-Puntos 3D (MediaPipe)",
            style = MaterialTheme.typography.titleSmall,
          )
          Text(
            text =
              when (state) {
                is HandModelState.Ready ->
                  "Activo (${state.sourceLabel}) • Desbloquea Puño, 2/3 Dedos, OK, Pulgar ↑/↓, Empuje Z y Perilla."
                is HandModelState.Downloading ->
                  "Descargando modelo neural... ${(state.progress * 100).toInt()}%"
                is HandModelState.Error -> state.message
                HandModelState.NotInstalled ->
                  "Descarga hand_landmarker.task (7.5 MB) para rastrear los 21 puntos 3D de tus dedos."
              },
            style = MaterialTheme.typography.bodySmall,
            color =
              if (state is HandModelState.Error) MaterialTheme.colorScheme.error
              else MaterialTheme.colorScheme.onSurfaceVariant,
          )
        }
        if (state is HandModelState.Ready && state.sourceLabel != "Incluido en APK") {
          IconButton(
            onClick = onDelete,
            modifier = Modifier.testTag("delete_hand_model_button"),
          ) {
            Icon(
              imageVector = Icons.Rounded.DeleteOutline,
              contentDescription = "Eliminar modelo descargado",
              tint = MaterialTheme.colorScheme.onSurfaceVariant,
            )
          }
        }
      }

      if (state is HandModelState.Downloading) {
        LinearProgressIndicator(
          progress = { state.progress.coerceIn(0f, 1f) },
          modifier = Modifier.fillMaxWidth().height(6.dp).clip(RoundedCornerShape(50)),
        )
      } else if (state !is HandModelState.Ready) {
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
          Button(
            onClick = onDownload,
            modifier = Modifier.weight(1f).testTag("download_hand_model_button"),
            shape = RoundedCornerShape(12.dp),
          ) {
            Icon(
              imageVector = Icons.Rounded.CloudDownload,
              contentDescription = null,
              modifier = Modifier.size(18.dp),
            )
            Spacer(modifier = Modifier.width(6.dp))
            Text("Descargar (7.5 MB)")
          }
          OutlinedButton(
            onClick = onImport,
            modifier = Modifier.testTag("import_hand_model_button"),
            shape = RoundedCornerShape(12.dp),
          ) {
            Icon(
              imageVector = Icons.Rounded.FolderOpen,
              contentDescription = null,
              modifier = Modifier.size(18.dp),
            )
            Spacer(modifier = Modifier.width(6.dp))
            Text("Importar .task")
          }
        }
      }
    }
  }
}
