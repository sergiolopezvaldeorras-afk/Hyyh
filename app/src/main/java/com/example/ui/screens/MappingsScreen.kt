package com.example.ui.screens

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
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
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Add
import androidx.compose.material.icons.rounded.AutoAwesome
import androidx.compose.material.icons.rounded.ChevronRight
import androidx.compose.material.icons.rounded.DeleteOutline
import androidx.compose.material.icons.rounded.Gesture
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.unit.dp
import com.example.data.GesturePreferencesRepository
import com.example.model.AppProfile
import com.example.model.CustomGestureTemplate
import com.example.model.DeviceAction
import com.example.model.GestureMappingConfig
import com.example.model.GestureType
import com.example.model.NormalizedPoint
import com.example.service.AppProfileMonitor
import com.example.ui.components.ActionPickerSheetContent
import com.example.ui.components.CustomGestureRecorderDialog
import com.example.ui.components.icon
import com.example.ui.theme.LocalGestoColors
import kotlin.math.max

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
fun MappingsScreen(
  mappings: List<GestureMappingConfig>,
  customTemplates: List<CustomGestureTemplate>,
  activeProfile: AppProfile,
  autoSwitchProfiles: Boolean,
  manualProfile: AppProfile,
  isDetectorActive: Boolean,
  isRecordingCustom: Boolean,
  liveRecordingTrail: List<NormalizedPoint>,
  isAccessibilityEnabled: Boolean,
  mirrorHorizontal: Boolean = true,
  onSelectAction: (GestureType, DeviceAction) -> Unit,
  onToggleGesture: (GestureType, Boolean, AppProfile) -> Unit,
  onUpdateProfileSettings: (autoSwitch: Boolean?, manualProfile: AppProfile?) -> Unit,
  onStartRecording: () -> Unit,
  onStopRecording: () -> List<NormalizedPoint>,
  onClearCapturedSamples: () -> Unit = {},
  onSaveCustomTemplate: (
    name: String,
    action: DeviceAction,
    rawPoints: List<NormalizedPoint>,
    useCapturedSamples: Boolean,
    onResult: (Boolean) -> Unit,
  ) -> Boolean,
  onToggleCustomTemplate: (id: String, enabled: Boolean) -> Unit,
  onToggleCustomTemplateForProfile: (id: String, profile: AppProfile, enabled: Boolean) -> Unit =
    { id, _, enabled -> onToggleCustomTemplate(id, enabled) },
  onDeleteCustomTemplate: (id: String) -> Unit,
  modifier: Modifier = Modifier,
) {
  var editingGestureName by rememberSaveable { mutableStateOf<String?>(null) }
  val editingGesture =
    remember(editingGestureName, mappings) {
      editingGestureName?.let { name -> mappings.firstOrNull { it.gesture.name == name } }
    }
  var showRecorderDialog by rememberSaveable { mutableStateOf(false) }
  val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)

  if (editingGesture != null) {
    val active = editingGesture
    val sheetProfileOverride = AppProfileMonitor.profileActionFor(activeProfile, active.gesture)
    ModalBottomSheet(
      onDismissRequest = { editingGestureName = null },
      sheetState = sheetState,
      containerColor = MaterialTheme.colorScheme.surface,
    ) {
      ActionPickerSheetContent(
        gestureConfig = active,
        activeProfile = activeProfile,
        profileOverride = sheetProfileOverride,
        isAccessibilityEnabled = isAccessibilityEnabled,
        onPickAction = { chosen ->
          onSelectAction(active.gesture, chosen)
          editingGestureName = null
        },
      )
    }
  }

  if (showRecorderDialog) {
    CustomGestureRecorderDialog(
      isDetectorActive = isDetectorActive,
      isRecording = isRecordingCustom,
      mirrorHorizontal = mirrorHorizontal,
      atTemplateLimit = customTemplates.size >= GesturePreferencesRepository.MAX_CUSTOM_TEMPLATES,
      liveCameraTrail = liveRecordingTrail,
      onStartCapture = onStartRecording,
      onStopCapture = onStopRecording,
      onClearCapturedSamples = onClearCapturedSamples,
      onSave = { name, action, pts, useCapturedSamples, onResult ->
        onSaveCustomTemplate(name, action, pts, useCapturedSamples) { saved ->
          if (saved) {
            showRecorderDialog = false
          }
          onResult(saved)
        }
      },
      onDismiss = {
        if (isRecordingCustom) {
          onStopRecording()
        }
        onClearCapturedSamples()
        showRecorderDialog = false
      },
    )
  }

  Box(modifier = modifier.fillMaxSize(), contentAlignment = Alignment.TopCenter) {
    LazyColumn(
      modifier = Modifier.fillMaxWidth().widthIn(max = 640.dp).testTag("mappings_list"),
      contentPadding = PaddingValues(horizontal = 16.dp, vertical = 14.dp),
      verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
      item(key = "header_mappings") {
        Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
          Text(text = "Gestos y Perfiles", style = MaterialTheme.typography.headlineMedium)
          Text(
            text =
              "Configura perfiles automáticos por aplicación, graba gestos personalizados DTW y asigna acciones.",
            style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
          )
        }
      }

      // App-Aware Profiles Card
      item(key = "app_profiles_card") {
        Card(
          colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
          shape = RoundedCornerShape(20.dp),
          border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline),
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
                imageVector = Icons.Rounded.AutoAwesome,
                contentDescription = null,
                tint = MaterialTheme.colorScheme.primary,
                modifier = Modifier.size(20.dp),
              )
              Spacer(modifier = Modifier.width(8.dp))
              Column(modifier = Modifier.weight(1f)) {
                Text("Perfiles automáticos por app", style = MaterialTheme.typography.titleSmall)
                Text(
                  text = "Adapta los gestos al abrir TikTok/Reels, Spotify, Lectura o Cámara.",
                  style = MaterialTheme.typography.bodySmall,
                  color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
              }
              Switch(
                checked = autoSwitchProfiles,
                onCheckedChange = { onUpdateProfileSettings(it, null) },
                modifier = Modifier.testTag("switch_auto_profiles"),
              )
            }

            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
              AppProfile.entries.forEach { profile ->
                val isSelected =
                  if (autoSwitchProfiles) activeProfile == profile else manualProfile == profile
                FilterChip(
                  selected = isSelected,
                  onClick = {
                    onUpdateProfileSettings(if (autoSwitchProfiles) false else null, profile)
                  },
                  label = { Text(profile.shortLabel, style = MaterialTheme.typography.labelSmall) },
                  modifier = Modifier.testTag("profile_chip_${profile.name.lowercase()}"),
                )
              }
            }

            Text(
              text = "${activeProfile.label}: ${activeProfile.description}",
              style = MaterialTheme.typography.bodySmall,
              color = MaterialTheme.colorScheme.primary,
            )
            if (!autoSwitchProfiles) {
              Text(
                text =
                  "Modo manual fijo en «${manualProfile.shortLabel}» (activa el interruptor para volver a Auto).",
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.testTag("manual_profile_hint_text"),
              )
            }
          }
        }
      }

      // Custom DTW Gestures Section
      item(key = "dtw_header") {
        Row(
          modifier = Modifier.fillMaxWidth().padding(top = 4.dp),
          horizontalArrangement = Arrangement.SpaceBetween,
          verticalAlignment = Alignment.CenterVertically,
        ) {
          Column(modifier = Modifier.weight(1f)) {
            Text("Gestos Personalizados (DTW)", style = MaterialTheme.typography.titleMedium)
            Text(
              text = "Dibuja formas en el aire (círculo, Z, L) y reconócelas por trayectoria.",
              style = MaterialTheme.typography.bodySmall,
              color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
          }
          Spacer(modifier = Modifier.width(8.dp))
          FilledTonalButton(
            onClick = { showRecorderDialog = true },
            modifier = Modifier.testTag("open_dtw_recorder_button"),
          ) {
            Icon(
              imageVector = Icons.Rounded.Add,
              contentDescription = null,
              modifier = Modifier.size(18.dp),
            )
            Spacer(modifier = Modifier.width(4.dp))
            Text("Grabar")
          }
        }
      }

      if (customTemplates.isEmpty()) {
        item(key = "dtw_empty") {
          Surface(
            color = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.45f),
            shape = RoundedCornerShape(16.dp),
          ) {
            Row(
              modifier = Modifier.fillMaxWidth().padding(14.dp),
              verticalAlignment = Alignment.CenterVertically,
            ) {
              Icon(
                imageVector = Icons.Rounded.Gesture,
                contentDescription = null,
                tint = MaterialTheme.colorScheme.primary,
                modifier = Modifier.size(24.dp),
              )
              Spacer(modifier = Modifier.width(12.dp))
              Text(
                text = "Aún no tienes trazos personalizados. Pulsa «Grabar» para crear uno.",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
              )
            }
          }
        }
      } else {
        items(items = customTemplates, key = { "dtw_${it.id}" }) { tpl ->
          CustomTemplateCard(
            template = tpl,
            activeProfile = activeProfile,
            mirrorHorizontal = mirrorHorizontal,
            onToggle = { onToggleCustomTemplate(tpl.id, it) },
            onToggleProfile = { enabled ->
              onToggleCustomTemplateForProfile(tpl.id, activeProfile, enabled)
            },
            onDelete = { onDeleteCustomTemplate(tpl.id) },
          )
        }
      }

      item(key = "base_gestures_title") {
        Text(
          text = "Gestos Base (${activeProfile.shortLabel})",
          style = MaterialTheme.typography.titleMedium,
          modifier = Modifier.padding(top = 6.dp),
        )
      }

      items(items = mappings, key = { it.gesture.name }) { config ->
        val profileOverride = AppProfileMonitor.profileActionFor(activeProfile, config.gesture)
        val (effectiveEnabled, effectiveAction) =
          AppProfileMonitor.effectiveMapping(activeProfile, config.gesture, config)
        val isProfileMuted =
          activeProfile != AppProfile.GENERAL && profileOverride == DeviceAction.NONE
        val displayedAction =
          if (isProfileMuted) DeviceAction.NONE
          else if (effectiveEnabled) effectiveAction
          else config.action
        val showProfileBadge =
          activeProfile != AppProfile.GENERAL &&
            profileOverride != null &&
            (isProfileMuted || (effectiveEnabled && effectiveAction == profileOverride))
        GestureMappingCard(
          config = config,
          activeProfile = activeProfile,
          effectiveEnabled = effectiveEnabled,
          effectiveAction = displayedAction,
          isProfileOverride = showProfileBadge,
          isProfileMuted = isProfileMuted,
          isAccessibilityEnabled = isAccessibilityEnabled,
          onClick = { editingGestureName = config.gesture.name },
          onToggle = { enabled -> onToggleGesture(config.gesture, enabled, activeProfile) },
        )
      }

      item(key = "bottom_spacer") { Spacer(modifier = Modifier.height(12.dp)) }
    }
  }
}

@Composable
private fun CustomTemplateCard(
  template: CustomGestureTemplate,
  activeProfile: AppProfile,
  mirrorHorizontal: Boolean,
  onToggle: (Boolean) -> Unit,
  onToggleProfile: (Boolean) -> Unit,
  onDelete: () -> Unit,
) {
  val primary = MaterialTheme.colorScheme.primary
  val enabledInProfile = template.isEnabledForProfile(activeProfile)
  Card(
    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
    shape = RoundedCornerShape(18.dp),
    border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline),
  ) {
    Column(modifier = Modifier.fillMaxWidth().padding(12.dp)) {
      Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
      ) {
        // Mini normalized trajectory preview
        Box(
          modifier =
            Modifier.size(48.dp)
              .clip(RoundedCornerShape(12.dp))
              .background(MaterialTheme.colorScheme.surfaceVariant),
          contentAlignment = Alignment.Center,
        ) {
          Canvas(modifier = Modifier.fillMaxSize().padding(6.dp)) {
            val pts = template.points
            if (pts.size >= 2) {
              val minX = pts.minOf { it.x }
              val maxX = pts.maxOf { it.x }
              val minY = pts.minOf { it.y }
              val maxY = pts.maxOf { it.y }
              val span = max(maxX - minX, maxY - minY).coerceAtLeast(0.1f)
              val flipCameraPreviewX =
                template.recordedMirrored != mirrorHorizontal &&
                  template.spatioTemporalSamples.isNotEmpty()
              val path = Path()
              pts.forEachIndexed { idx, pt ->
                val normX = if (flipCameraPreviewX) (maxX - pt.x) / span else (pt.x - minX) / span
                val px = normX * size.width
                val py = ((pt.y - minY) / span) * size.height
                if (idx == 0) path.moveTo(px, py) else path.lineTo(px, py)
              }
              drawPath(
                path = path,
                color = primary,
                style = Stroke(width = 2.5.dp.toPx(), cap = StrokeCap.Round, join = StrokeJoin.Round),
              )
            }
          }
        }
        Spacer(modifier = Modifier.width(12.dp))
        Column(modifier = Modifier.weight(1f)) {
          Text(text = template.name, style = MaterialTheme.typography.titleSmall)
          Text(
            text = "→ ${template.action.displayName}",
            style = MaterialTheme.typography.bodySmall,
            color = LocalGestoColors.current.signalGreen,
          )
        }
        Switch(
          checked = template.enabled,
          onCheckedChange = onToggle,
          modifier = Modifier.testTag("switch_custom_template_${template.id}"),
        )
        IconButton(onClick = onDelete) {
          Icon(
            imageVector = Icons.Rounded.DeleteOutline,
            contentDescription = "Eliminar gesto personalizado",
            tint = MaterialTheme.colorScheme.onSurfaceVariant,
          )
        }
      }
      if (activeProfile != AppProfile.GENERAL && template.enabled) {
        Spacer(modifier = Modifier.height(6.dp))
        FilterChip(
          selected = enabledInProfile,
          onClick = { onToggleProfile(!enabledInProfile) },
          label = {
            Text(
              text =
                if (enabledInProfile) "Activo en ${activeProfile.shortLabel}"
                else "Silenciado en ${activeProfile.shortLabel}",
              style = MaterialTheme.typography.labelSmall,
            )
          },
          modifier = Modifier.testTag("custom_profile_chip_${template.id}"),
        )
      }
    }
  }
}

@Composable
private fun GestureMappingCard(
  config: GestureMappingConfig,
  activeProfile: AppProfile,
  effectiveEnabled: Boolean,
  effectiveAction: DeviceAction,
  isProfileOverride: Boolean,
  isProfileMuted: Boolean,
  isAccessibilityEnabled: Boolean,
  onClick: () -> Unit,
  onToggle: (Boolean) -> Unit,
) {
  val gestoColors = LocalGestoColors.current
  val needsAcc = effectiveEnabled && effectiveAction.requiresAccessibility && !isAccessibilityEnabled

  Card(
    modifier =
      Modifier.fillMaxWidth()
        .clip(RoundedCornerShape(20.dp))
        .clickable(onClick = onClick)
        .testTag("mapping_card_${config.gesture.name.lowercase()}"),
    colors =
      CardDefaults.cardColors(
        containerColor =
          if (effectiveEnabled && effectiveAction != DeviceAction.NONE) {
            MaterialTheme.colorScheme.surface
          } else {
            MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.55f)
          }
      ),
    shape = RoundedCornerShape(20.dp),
    border =
      BorderStroke(
        1.dp,
        if (effectiveEnabled && effectiveAction != DeviceAction.NONE) {
          MaterialTheme.colorScheme.outline
        } else {
          MaterialTheme.colorScheme.outline.copy(alpha = 0.4f)
        },
      ),
  ) {
    Column(modifier = Modifier.fillMaxWidth().padding(16.dp)) {
      Row(verticalAlignment = Alignment.CenterVertically) {
        Box(
          modifier =
            Modifier.size(46.dp)
              .clip(RoundedCornerShape(14.dp))
              .background(
                if (effectiveEnabled) MaterialTheme.colorScheme.primaryContainer
                else MaterialTheme.colorScheme.surfaceVariant
              ),
          contentAlignment = Alignment.Center,
        ) {
          Icon(
            imageVector = config.gesture.icon(),
            contentDescription = config.gesture.displayName,
            tint =
              if (effectiveEnabled) MaterialTheme.colorScheme.primary
              else MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.size(24.dp),
          )
        }
        Spacer(modifier = Modifier.width(12.dp))
        Column(modifier = Modifier.weight(1f)) {
          Text(text = config.gesture.displayName, style = MaterialTheme.typography.titleMedium)
          Text(
            text = config.gesture.howToPerform,
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
          )
        }
        Spacer(modifier = Modifier.width(8.dp))
        Switch(
          checked = if (isProfileMuted) false else effectiveEnabled,
          onCheckedChange = onToggle,
          enabled = !isProfileMuted,
          modifier = Modifier.testTag("switch_gesture_${config.gesture.name.lowercase()}"),
        )
      }

      Spacer(modifier = Modifier.height(12.dp))

      Surface(color = MaterialTheme.colorScheme.surfaceVariant, shape = RoundedCornerShape(12.dp)) {
        Row(
          modifier = Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 10.dp),
          verticalAlignment = Alignment.CenterVertically,
        ) {
          Icon(
            imageVector = effectiveAction.icon(),
            contentDescription = null,
            tint =
              if (effectiveAction == DeviceAction.NONE) MaterialTheme.colorScheme.onSurfaceVariant
              else gestoColors.signalGreen,
            modifier = Modifier.size(18.dp),
          )
          Spacer(modifier = Modifier.width(8.dp))
          Column(modifier = Modifier.weight(1f)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
              Text(text = effectiveAction.displayName, style = MaterialTheme.typography.labelLarge)
              if (isProfileOverride) {
                Spacer(modifier = Modifier.width(6.dp))
                Text(
                  text = "(Perfil ${activeProfile.shortLabel})",
                  style = MaterialTheme.typography.labelSmall,
                  color = MaterialTheme.colorScheme.primary,
                )
              }
            }
            if (isProfileOverride && (config.action != effectiveAction || isProfileMuted)) {
              Text(
                text =
                  if (isProfileMuted) {
                    "Base General: ${config.action.displayName} • Silenciado en ${activeProfile.shortLabel}"
                  } else {
                    "Base General: ${config.action.displayName} (toca para editar General)"
                  },
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
              )
            }
            if (needsAcc) {
              Text(
                text = "Requiere activar Accesibilidad",
                style = MaterialTheme.typography.labelSmall,
                color = gestoColors.amberPulse,
              )
            }
          }
          Icon(
            imageVector = Icons.Rounded.ChevronRight,
            contentDescription = "Cambiar acción",
            tint = MaterialTheme.colorScheme.onSurfaceVariant,
          )
        }
      }
    }
  }
}
