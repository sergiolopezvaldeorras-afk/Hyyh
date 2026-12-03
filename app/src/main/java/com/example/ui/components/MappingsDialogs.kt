package com.example.ui.components

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.AccessibilityNew
import androidx.compose.material.icons.rounded.Check
import androidx.compose.material.icons.rounded.FiberManualRecord
import androidx.compose.material.icons.rounded.Stop
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.saveable.listSaver
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.example.data.GesturePreferencesRepository
import com.example.model.ActionCategory
import com.example.model.AppProfile
import com.example.model.DeviceAction
import com.example.model.GestureMappingConfig
import com.example.model.NormalizedPoint
import com.example.ui.theme.LocalGestoColors
import com.example.vision.DtwGestureEngine
import kotlin.math.hypot
import kotlinx.coroutines.delay

internal val NormalizedPointListSaver =
  listSaver<List<NormalizedPoint>, Float>(
    save = { points -> points.flatMap { listOf(it.x, it.y) } },
    restore = { flat ->
      flat.chunked(2).mapNotNull { pair ->
        if (pair.size == 2) NormalizedPoint(pair[0], pair[1]) else null
      }
    },
  )

@Composable
internal fun CustomGestureRecorderDialog(
  isDetectorActive: Boolean,
  isRecording: Boolean,
  mirrorHorizontal: Boolean,
  atTemplateLimit: Boolean,
  liveCameraTrail: List<NormalizedPoint>,
  onStartCapture: () -> Unit,
  onStopCapture: () -> List<NormalizedPoint>,
  onClearCapturedSamples: () -> Unit,
  onSave: (String, DeviceAction, List<NormalizedPoint>, Boolean, (Boolean) -> Unit) -> Boolean,
  onDismiss: () -> Unit,
) {
  var name by rememberSaveable { mutableStateOf("") }
  var selectedActionName by rememberSaveable { mutableStateOf(DeviceAction.GLOBAL_RECENTS.name) }
  val selectedAction =
    DeviceAction.entries.firstOrNull { it.name == selectedActionName } ?: DeviceAction.GLOBAL_RECENTS
  var actionMenuExpanded by remember { mutableStateOf(false) }
  var capturedPoints by
    rememberSaveable(stateSaver = NormalizedPointListSaver) { mutableStateOf(emptyList()) }
  var usedCameraCapture by rememberSaveable { mutableStateOf(false) }
  var drawnFallback by
    rememberSaveable(stateSaver = NormalizedPointListSaver) { mutableStateOf(emptyList()) }
  var captureWarning by rememberSaveable { mutableStateOf<String?>(null) }
  var isSaving by remember { mutableStateOf(false) }
  var secondsLeft by rememberSaveable { mutableIntStateOf(0) }

  val latestIsRecording by rememberUpdatedState(isRecording)
  val latestOnStopCapture by rememberUpdatedState(onStopCapture)
  val latestOnClearCapturedSamples by rememberUpdatedState(onClearCapturedSamples)
  DisposableEffect(Unit) {
    onDispose {
      if (latestIsRecording) {
        latestOnStopCapture()
        latestOnClearCapturedSamples()
      }
    }
  }

  LaunchedEffect(isRecording) {
    if (isRecording) {
      if (secondsLeft !in 1..3) {
        secondsLeft = 3
      }
      while (secondsLeft > 0) {
        delay(1000L)
        secondsLeft--
      }
      val snap = onStopCapture()
      if (snap.size >= 6) {
        drawnFallback = emptyList()
        capturedPoints = snap
        usedCameraCapture = true
        captureWarning = null
      } else {
        onClearCapturedSamples()
        captureWarning =
          "Trazo muy corto (${snap.size} pts, mínimo 6). Mueve más la mano o dibuja con el dedo."
      }
    } else {
      secondsLeft = 0
    }
  }

  val previewPoints =
    when {
      isRecording -> liveCameraTrail
      capturedPoints.isNotEmpty() -> capturedPoints
      else -> drawnFallback
    }

  val primary = MaterialTheme.colorScheme.primary
  val green = LocalGestoColors.current.signalGreen

  val dialogScrollState = rememberScrollState()
  val flipCameraPreviewX = !mirrorHorizontal && (isRecording || usedCameraCapture)

  AlertDialog(
    onDismissRequest = onDismiss,
    title = { Text("Grabar Gesto en el Aire (DTW)") },
    text = {
      Column(
        modifier = Modifier.verticalScroll(dialogScrollState),
        verticalArrangement = Arrangement.spacedBy(10.dp),
      ) {
        Text(
          text =
            if (isDetectorActive) {
              "Pulsa «Capturar 3s» y dibuja la forma frente a la cámara frontal, o trázala aquí abajo con el dedo."
            } else {
              "Dibuja el trazo aquí abajo con el dedo (o activa el detector para grabarlo en el aire)."
            },
          style = MaterialTheme.typography.bodySmall,
          color = MaterialTheme.colorScheme.onSurfaceVariant,
        )

        Box(
          modifier =
            Modifier.fillMaxWidth()
              .height(160.dp)
              .clip(RoundedCornerShape(16.dp))
              .background(MaterialTheme.colorScheme.surfaceVariant)
              .pointerInput(isRecording) {
                if (!isRecording) {
                  detectDragGestures(
                    onDragStart = { offset ->
                      capturedPoints = emptyList()
                      usedCameraCapture = false
                      captureWarning = null
                      onClearCapturedSamples()
                      drawnFallback =
                        listOf(
                          NormalizedPoint(
                            (offset.x / size.width).coerceIn(0f, 1f),
                            (offset.y / size.height).coerceIn(0f, 1f),
                          )
                        )
                    },
                    onDrag = { change, _ ->
                      change.consume()
                      val nextPt =
                        NormalizedPoint(
                          (change.position.x / size.width).coerceIn(0f, 1f),
                          (change.position.y / size.height).coerceIn(0f, 1f),
                        )
                      val lastPt = drawnFallback.lastOrNull()
                      val dist =
                        if (lastPt == null) 1f else hypot(nextPt.x - lastPt.x, nextPt.y - lastPt.y)
                      if (
                        dist >= 0.01f &&
                          drawnFallback.size < GesturePreferencesRepository.MAX_DRAWN_POINTS
                      ) {
                        drawnFallback = drawnFallback + nextPt
                      }
                    },
                  )
                }
              }
        ) {
          Canvas(modifier = Modifier.fillMaxSize().padding(12.dp)) {
            if (previewPoints.size >= 2) {
              val path = Path()
              val firstX = if (flipCameraPreviewX) 1f - previewPoints.first().x else previewPoints.first().x
              path.moveTo(firstX * size.width, previewPoints.first().y * size.height)
              for (i in 1 until previewPoints.size) {
                val nextX = if (flipCameraPreviewX) 1f - previewPoints[i].x else previewPoints[i].x
                path.lineTo(nextX * size.width, previewPoints[i].y * size.height)
              }
              drawPath(
                path = path,
                color = if (isRecording) green else primary,
                style = Stroke(width = 4.dp.toPx(), cap = StrokeCap.Round, join = StrokeJoin.Round),
              )
            }
          }
          if (previewPoints.isEmpty()) {
            Text(
              text = if (isRecording) "Mueve tu mano ahora (${secondsLeft}s)..." else "Área de trazo",
              style = MaterialTheme.typography.bodySmall,
              color = MaterialTheme.colorScheme.onSurfaceVariant,
              modifier = Modifier.align(Alignment.Center),
            )
          }
        }

        captureWarning?.let { warning ->
          Text(
            text = warning,
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.error,
            modifier = Modifier.testTag("capture_warning_text"),
          )
        }

        if (isDetectorActive) {
          OutlinedButton(
            onClick = {
              if (isRecording) {
                val snap = onStopCapture()
                if (snap.size >= 6) {
                  drawnFallback = emptyList()
                  capturedPoints = snap
                  usedCameraCapture = true
                  captureWarning = null
                } else {
                  onClearCapturedSamples()
                  captureWarning =
                    "Trazo muy corto (${snap.size} pts, mínimo 6). Mueve más la mano o dibuja con el dedo."
                }
              } else {
                capturedPoints = emptyList()
                usedCameraCapture = false
                captureWarning = null
                onStartCapture()
              }
            },
            modifier = Modifier.fillMaxWidth().testTag("capture_air_gesture_button"),
          ) {
            Icon(
              imageVector = if (isRecording) Icons.Rounded.Stop else Icons.Rounded.FiberManualRecord,
              contentDescription = null,
              tint = if (isRecording) MaterialTheme.colorScheme.error else green,
              modifier = Modifier.size(18.dp),
            )
            Spacer(modifier = Modifier.width(8.dp))
            Text(if (isRecording) "Detener (${secondsLeft}s)" else "Capturar en el aire (3s)")
          }
        }

        OutlinedTextField(
          value = name,
          onValueChange = {
            name = it.take(GesturePreferencesRepository.MAX_TEMPLATE_NAME_LENGTH)
          },
          label = { Text("Nombre del gesto (ej. Círculo, Z)") },
          singleLine = true,
          modifier = Modifier.fillMaxWidth().testTag("custom_gesture_name_input"),
        )

        Box(modifier = Modifier.fillMaxWidth()) {
          OutlinedButton(
            onClick = { actionMenuExpanded = true },
            modifier = Modifier.fillMaxWidth(),
          ) {
            Text("Acción: ${selectedAction.displayName}")
          }
          DropdownMenu(
            expanded = actionMenuExpanded,
            onDismissRequest = { actionMenuExpanded = false },
          ) {
            DeviceAction.entries
              .filter { it != DeviceAction.NONE }
              .forEach { action ->
                DropdownMenuItem(
                  text = { Text(action.displayName) },
                  onClick = {
                    selectedActionName = action.name
                    actionMenuExpanded = false
                  },
                )
              }
          }
        }
      }
    },
    confirmButton = {
      Button(
        onClick = {
          if (atTemplateLimit) {
            captureWarning =
              "Límite de ${GesturePreferencesRepository.MAX_CUSTOM_TEMPLATES} gestos alcanzado. Elimina alguno antes de guardar."
            return@Button
          }
          if (DtwGestureEngine.normalizeAndResample(previewPoints).isEmpty()) {
            captureWarning = "Trazo insuficiente o demasiado corto. Dibuja un gesto más amplio."
            return@Button
          }
          if (!DtwGestureEngine.isCurvedCustomShape(previewPoints, minPoints = 6)) {
            captureWarning =
              "Trazo demasiado recto: dibuja una forma curva o angular (círculo, L, Z o V) para que el detector DTW pueda distinguirlo."
            return@Button
          }
          isSaving = true
          val accepted =
            onSave(name.ifBlank { "Trazo aéreo" }, selectedAction, previewPoints, usedCameraCapture) { saved ->
              isSaving = false
              if (!saved) {
                captureWarning = "No se pudo guardar el gesto (límite alcanzado o trazo inválido)."
              }
            }
          if (!accepted) {
            isSaving = false
            captureWarning = "No se pudo guardar el gesto (límite alcanzado o trazo inválido)."
          }
        },
        enabled = previewPoints.size >= 6 && !isRecording && !isSaving,
        modifier = Modifier.testTag("save_custom_gesture_button"),
      ) {
        Text("Guardar")
      }
    },
    dismissButton = { TextButton(onClick = onDismiss) { Text("Cancelar") } },
  )
}

@Composable
internal fun ActionPickerSheetContent(
  gestureConfig: GestureMappingConfig,
  activeProfile: AppProfile,
  profileOverride: DeviceAction?,
  isAccessibilityEnabled: Boolean,
  onPickAction: (DeviceAction) -> Unit,
) {
  val grouped = remember {
    listOf(
        ActionCategory.MEDIA,
        ActionCategory.SYSTEM,
        ActionCategory.TOUCH,
        ActionCategory.NONE,
      )
      .map { cat -> cat to DeviceAction.entries.filter { it.category == cat } }
  }

  LazyColumn(
    modifier = Modifier.fillMaxWidth(),
    contentPadding = PaddingValues(start = 18.dp, end = 18.dp, bottom = 28.dp),
    verticalArrangement = Arrangement.spacedBy(8.dp),
  ) {
    item(key = "sheet_title") {
      Column(
        modifier = Modifier.padding(bottom = 8.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp),
      ) {
        Text(
          text = "Acción base para «${gestureConfig.gesture.displayName}»",
          style = MaterialTheme.typography.titleLarge,
        )
        Text(
          text = gestureConfig.gesture.description,
          style = MaterialTheme.typography.bodySmall,
          color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        if (activeProfile != AppProfile.GENERAL && profileOverride != null) {
          Surface(
            color = MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.6f),
            shape = RoundedCornerShape(12.dp),
          ) {
            Text(
              text =
                "Editando acción base para perfil General. Mientras «${activeProfile.shortLabel}» esté activo usará «${profileOverride.displayName}» automáticamente (elegir «Sin acción» desactiva este gesto en todos los perfiles).",
              style = MaterialTheme.typography.bodySmall,
              color = MaterialTheme.colorScheme.onPrimaryContainer,
              modifier = Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 8.dp),
            )
          }
        }
      }
    }

    grouped.forEach { (category, actions) ->
      item(key = "cat_${category.name}") {
        Text(
          text = category.label.uppercase(),
          style = MaterialTheme.typography.labelSmall,
          fontWeight = FontWeight.Bold,
          color = MaterialTheme.colorScheme.primary,
          modifier = Modifier.padding(top = 8.dp, bottom = 2.dp),
        )
      }
      items(items = actions, key = { it.name }) { action ->
        val selected = action == gestureConfig.action
        Surface(
          modifier =
            Modifier.fillMaxWidth()
              .clip(RoundedCornerShape(14.dp))
              .clickable { onPickAction(action) }
              .testTag("pick_action_${action.name.lowercase()}"),
          color =
            if (selected) MaterialTheme.colorScheme.primaryContainer
            else MaterialTheme.colorScheme.surfaceVariant,
          shape = RoundedCornerShape(14.dp),
        ) {
          Row(
            modifier = Modifier.fillMaxWidth().padding(horizontal = 14.dp, vertical = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
          ) {
            Box(
              modifier =
                Modifier.size(34.dp)
                  .clip(CircleShape)
                  .background(MaterialTheme.colorScheme.surface),
              contentAlignment = Alignment.Center,
            ) {
              Icon(
                imageVector = action.icon(),
                contentDescription = null,
                tint =
                  if (selected) MaterialTheme.colorScheme.primary
                  else MaterialTheme.colorScheme.onSurface,
                modifier = Modifier.size(18.dp),
              )
            }
            Spacer(modifier = Modifier.width(12.dp))
            Column(modifier = Modifier.weight(1f)) {
              Row(verticalAlignment = Alignment.CenterVertically) {
                Text(text = action.displayName, style = MaterialTheme.typography.titleSmall)
                if (action.requiresAccessibility && !isAccessibilityEnabled) {
                  Spacer(modifier = Modifier.width(6.dp))
                  Icon(
                    imageVector = Icons.Rounded.AccessibilityNew,
                    contentDescription = "Requiere Accesibilidad",
                    tint = LocalGestoColors.current.amberPulse,
                    modifier = Modifier.size(14.dp),
                  )
                }
              }
              Text(
                text = action.description,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
              )
            }
            if (selected) {
              Icon(
                imageVector = Icons.Rounded.Check,
                contentDescription = "Seleccionado",
                tint = MaterialTheme.colorScheme.primary,
              )
            }
          }
        }
      }
    }
  }
}
