package com.example.vision

import com.example.model.CustomGestureTemplate
import com.example.model.NormalizedPoint
import com.example.model.SpatioTemporalSample
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Multi-Feature Spatio-Temporal Dynamic Time Warping (DTW) engine.
 * Supports 2D spatial trajectories plus multi-channel hand articulation (3D depth Z,
 * pinch openness, wrist twist angle, and normalized kinetic velocity) with an explicit
 * background / non-gesture rejection gate.
 */
object DtwGestureEngine {
  const val RESAMPLE_COUNT = 24

  fun wrapAngleRad(angle: Float): Float {
    val pi = PI.toFloat()
    val twoPi = (2.0 * PI).toFloat()
    var wrapped = (angle + pi) % twoPi
    if (wrapped < 0f) wrapped += twoPi
    return wrapped - pi
  }

  fun shortestAngleDeltaRad(from: Float, to: Float): Float = wrapAngleRad(to - from)

  fun isCurvedCustomShape(points: List<NormalizedPoint>, minPoints: Int = 6): Boolean {
    if (points.size < minPoints) return false
    val first = points.first()
    val last = points.last()
    val dxChord = last.x - first.x
    val dyChord = last.y - first.y
    val chord = hypot(dxChord, dyChord).coerceAtLeast(0.03f)
    var arcLen = 0f
    var maxPerpDist = 0f
    for (i in points.indices) {
      if (i > 0) {
        arcLen += hypot(points[i].x - points[i - 1].x, points[i].y - points[i - 1].y)
      }
      val cross = abs(dxChord * (first.y - points[i].y) - (first.x - points[i].x) * dyChord)
      val perp = cross / chord
      if (perp > maxPerpDist) maxPerpDist = perp
    }
    if (arcLen < 0.30f) return false
    val ratio = arcLen / chord
    val perpRatio = maxPerpDist / chord
    return ratio >= 1.28f || (maxPerpDist >= 0.085f && perpRatio >= 0.24f)
  }

  fun hasEarlyCurvatureOrCorner(points: List<NormalizedPoint>, minPoints: Int = 5): Boolean {
    if (points.size < minPoints) return false
    val first = points.first()
    val last = points.last()
    val dxChord = last.x - first.x
    val dyChord = last.y - first.y
    val chord = hypot(dxChord, dyChord).coerceAtLeast(0.03f)
    var arcLen = 0f
    var maxPerpDist = 0f
    var prevDx = 0f
    var prevDy = 0f
    var prevSegLen = 0f
    var hasCorner = false
    for (i in points.indices) {
      if (i > 0) {
        val dx = points[i].x - points[i - 1].x
        val dy = points[i].y - points[i - 1].y
        val seg = hypot(dx, dy)
        arcLen += seg
        if (seg >= 0.015f) {
          if (prevSegLen >= 0.015f) {
            val cosAngle = (dx * prevDx + dy * prevDy) / (seg * prevSegLen)
            if (cosAngle < 0.74f) {
              hasCorner = true
            }
          }
          prevDx = dx
          prevDy = dy
          prevSegLen = seg
        }
      }
      val cross = abs(dxChord * (first.y - points[i].y) - (first.x - points[i].x) * dyChord)
      val perp = cross / chord
      if (perp > maxPerpDist) maxPerpDist = perp
    }
    if (arcLen < 0.16f) return false
    return hasCorner || maxPerpDist >= 0.045f || (arcLen / chord) >= 1.18f
  }

  fun normalizeAndResample(
    points: List<NormalizedPoint>,
    targetCount: Int = RESAMPLE_COUNT,
  ): List<NormalizedPoint> {
    if (points.size < 4) return emptyList()

    val cumDist = FloatArray(points.size)
    var totalLen = 0f
    for (i in 1 until points.size) {
      val seg = hypot(points[i].x - points[i - 1].x, points[i].y - points[i - 1].y)
      totalLen += seg
      cumDist[i] = totalLen
    }
    if (totalLen < 0.08f) return emptyList()

    val resampled = ArrayList<NormalizedPoint>(targetCount)
    resampled.add(points.first())
    var srcIdx = 1
    for (k in 1 until targetCount - 1) {
      val targetDist = (k.toFloat() / (targetCount - 1)) * totalLen
      while (srcIdx < points.size - 1 && cumDist[srcIdx] < targetDist) {
        srcIdx++
      }
      val prevDist = cumDist[srcIdx - 1]
      val nextDist = cumDist[srcIdx]
      val span = (nextDist - prevDist).coerceAtLeast(1e-5f)
      val t = ((targetDist - prevDist) / span).coerceIn(0f, 1f)
      val p0 = points[srcIdx - 1]
      val p1 = points[srcIdx]
      resampled.add(
        NormalizedPoint(
          x = p0.x + (p1.x - p0.x) * t,
          y = p0.y + (p1.y - p0.y) * t,
        )
      )
    }
    resampled.add(points.last())

    val meanX = resampled.sumOf { it.x.toDouble() }.toFloat() / resampled.size
    val meanY = resampled.sumOf { it.y.toDouble() }.toFloat() / resampled.size
    val centered = resampled.map { NormalizedPoint(it.x - meanX, it.y - meanY) }

    val rms =
      sqrt(centered.sumOf { (it.x * it.x + it.y * it.y).toDouble() }.toFloat() / centered.size)
        .coerceAtLeast(0.03f)

    return centered.map { NormalizedPoint(it.x / rms, it.y / rms) }
  }

  fun normalizeSpatioTemporal(
    samples: List<SpatioTemporalSample>,
    targetCount: Int = RESAMPLE_COUNT,
  ): List<SpatioTemporalSample> {
    if (samples.size < 4) return emptyList()

    val cumDist = FloatArray(samples.size)
    var totalLen = 0f
    for (i in 1 until samples.size) {
      val seg = hypot(samples[i].x - samples[i - 1].x, samples[i].y - samples[i - 1].y)
      totalLen += seg
      cumDist[i] = totalLen
    }
    if (totalLen < 0.08f) return emptyList()

    val resampled = ArrayList<SpatioTemporalSample>(targetCount)
    resampled.add(samples.first())
    var srcIdx = 1
    for (k in 1 until targetCount - 1) {
      val targetDist = (k.toFloat() / (targetCount - 1)) * totalLen
      while (srcIdx < samples.size - 1 && cumDist[srcIdx] < targetDist) {
        srcIdx++
      }
      val prevDist = cumDist[srcIdx - 1]
      val nextDist = cumDist[srcIdx]
      val span = (nextDist - prevDist).coerceAtLeast(1e-5f)
      val t = ((targetDist - prevDist) / span).coerceIn(0f, 1f)
      val a = samples[srcIdx - 1]
      val b = samples[srcIdx]
      resampled.add(
        SpatioTemporalSample(
          x = a.x + (b.x - a.x) * t,
          y = a.y + (b.y - a.y) * t,
          z = a.z + (b.z - a.z) * t,
          pinchOpenness = a.pinchOpenness + (b.pinchOpenness - a.pinchOpenness) * t,
          wristAngleRad =
            wrapAngleRad(
              a.wristAngleRad + shortestAngleDeltaRad(a.wristAngleRad, b.wristAngleRad) * t
            ),
          velocity = a.velocity + (b.velocity - a.velocity) * t,
        )
      )
    }
    resampled.add(samples.last())

    val n = resampled.size.toFloat()
    val meanX = resampled.sumOf { it.x.toDouble() }.toFloat() / n
    val meanY = resampled.sumOf { it.y.toDouble() }.toFloat() / n
    val meanZ = resampled.sumOf { it.z.toDouble() }.toFloat() / n
    val sumSin = resampled.sumOf { sin(it.wristAngleRad.toDouble()) }
    val sumCos = resampled.sumOf { cos(it.wristAngleRad.toDouble()) }
    val meanAngle = atan2(sumSin, sumCos).toFloat()
    val maxVel = resampled.maxOfOrNull { it.velocity }?.coerceAtLeast(0.1f) ?: 1f

    val rms =
      sqrt(
          resampled
            .sumOf { ((it.x - meanX) * (it.x - meanX) + (it.y - meanY) * (it.y - meanY)).toDouble() }
            .toFloat() / n
        )
        .coerceAtLeast(0.03f)

    return resampled.map { s ->
      SpatioTemporalSample(
        x = (s.x - meanX) / rms,
        y = (s.y - meanY) / rms,
        z = (s.z - meanZ) / rms,
        pinchOpenness = s.pinchOpenness.coerceIn(0f, 1.5f),
        wristAngleRad = wrapAngleRad(s.wristAngleRad - meanAngle),
        velocity = (s.velocity / maxVel).coerceIn(0f, 1.5f),
      )
    }
  }

  fun hasArticulationSignal(samples: List<SpatioTemporalSample>, minPoints: Int = 8): Boolean {
    if (samples.size < minPoints) return false
    var minX = Float.POSITIVE_INFINITY
    var maxX = Float.NEGATIVE_INFINITY
    var minY = Float.POSITIVE_INFINITY
    var maxY = Float.NEGATIVE_INFINITY
    var minZ = Float.POSITIVE_INFINITY
    var maxZ = Float.NEGATIVE_INFINITY
    var minPinch = Float.POSITIVE_INFINITY
    var maxPinch = Float.NEGATIVE_INFINITY
    var maxWristDelta = 0f
    val firstWrist = samples.first().wristAngleRad
    for (s in samples) {
      if (s.x < minX) minX = s.x
      if (s.x > maxX) maxX = s.x
      if (s.y < minY) minY = s.y
      if (s.y > maxY) maxY = s.y
      if (s.z < minZ) minZ = s.z
      if (s.z > maxZ) maxZ = s.z
      if (s.pinchOpenness < minPinch) minPinch = s.pinchOpenness
      if (s.pinchOpenness > maxPinch) maxPinch = s.pinchOpenness
      val wDelta = abs(shortestAngleDeltaRad(firstWrist, s.wristAngleRad))
      if (wDelta > maxWristDelta) maxWristDelta = wDelta
    }
    val bboxDiag = hypot(maxX - minX, maxY - minY)
    if (bboxDiag < 0.08f) return false
    val hasZSignal = (maxZ - minZ) >= 0.045f && samples.any { abs(it.z) > 1e-4f }
    val hasPinchSignal =
      (maxPinch - minPinch) >= 0.25f && samples.any { abs(it.pinchOpenness - 0.5f) > 0.02f }
    val hasWristSignal = maxWristDelta >= 0.45f && samples.any { abs(it.wristAngleRad) > 1e-4f }
    return hasZSignal || hasPinchSignal || hasWristSignal
  }

  /**
   * Explicit non-gesture / idle-noise rejection gate.
   * Rejects micro-jitter, degenerate tiny scribbles, and random non-coherent background wandering.
   */
  fun passesNonGestureGate(samples: List<SpatioTemporalSample>): Boolean {
    if (samples.size < 8) return false

    var minX = Float.POSITIVE_INFINITY
    var maxX = Float.NEGATIVE_INFINITY
    var minY = Float.POSITIVE_INFINITY
    var maxY = Float.NEGATIVE_INFINITY
    var arcLen = 0f
    var reversals = 0
    var prevDx = 0f
    var prevDy = 0f
    var activeVelCount = 0

    for (i in samples.indices) {
      val s = samples[i]
      if (s.x < minX) minX = s.x
      if (s.x > maxX) maxX = s.x
      if (s.y < minY) minY = s.y
      if (s.y > maxY) maxY = s.y
      if (s.velocity > 0.06f) activeVelCount++

      if (i > 0) {
        val dx = s.x - samples[i - 1].x
        val dy = s.y - samples[i - 1].y
        val seg = hypot(dx, dy)
        arcLen += seg
        if (i >= 2 && seg > 0.008f) {
          val dot = dx * prevDx + dy * prevDy
          if (dot < -0.0001f) reversals++
        }
        if (seg > 0.005f) {
          prevDx = dx
          prevDy = dy
        }
      }
    }

    val bboxDiag = hypot(maxX - minX, maxY - minY)
    // Must span meaningful spatial amplitude and path length
    if (bboxDiag < 0.14f || arcLen < 0.28f) return false
    // Excessive rapid jitter reversals relative to length indicate random noise / fidgeting
    val reversalRatio = reversals.toFloat() / samples.size
    if (reversalRatio > 0.42f) return false
    // Require impulse unless the hand traced a strong, deliberate spatial contour slowly
    val hasVelTelemetry = samples.any { it.velocity > 0.01f }
    val strongSpatialPath = bboxDiag >= 0.22f && arcLen >= 0.42f
    if (hasVelTelemetry && activeVelCount < 2 && !strongSpatialPath) return false

    return true
  }

  fun computeDtwDistance(
    seqA: List<NormalizedPoint>,
    seqB: List<NormalizedPoint>,
    bandRadius: Int = 5,
  ): Float {
    val n = seqA.size
    val m = seqB.size
    if (n == 0 || m == 0) return Float.MAX_VALUE

    val inf = 1e9f
    val dp = Array(n + 1) { FloatArray(m + 1) { inf } }
    dp[0][0] = 0f

    val effBand = max(bandRadius, abs(n - m) + 1)
    for (i in 1..n) {
      val jStart = max(1, i - effBand)
      val jEnd = min(m, i + effBand)
      val pa = seqA[i - 1]
      for (j in jStart..jEnd) {
        val pb = seqB[j - 1]
        val cost = hypot(pa.x - pb.x, pa.y - pb.y)
        val bestPrev = min(dp[i - 1][j], min(dp[i][j - 1], dp[i - 1][j - 1]))
        dp[i][j] = cost + bestPrev
      }
    }

    return dp[n][m] / max(n, m).toFloat()
  }

  fun computeMultiFeatureDtwDistance(
    seqA: List<SpatioTemporalSample>,
    seqB: List<SpatioTemporalSample>,
    bandRadius: Int = 5,
  ): Float {
    val n = seqA.size
    val m = seqB.size
    if (n == 0 || m == 0) return Float.MAX_VALUE

    val hasZ = seqA.any { abs(it.z) > 1e-4f } && seqB.any { abs(it.z) > 1e-4f }
    val hasPinch =
      seqA.any { abs(it.pinchOpenness - 0.5f) > 0.02f } &&
        seqB.any { abs(it.pinchOpenness - 0.5f) > 0.02f }
    val hasWrist =
      seqA.any { abs(it.wristAngleRad) > 1e-4f } && seqB.any { abs(it.wristAngleRad) > 1e-4f }
    val hasVel = seqA.any { it.velocity > 0.01f } && seqB.any { it.velocity > 0.01f }

    val inf = 1e9f
    val dp = Array(n + 1) { FloatArray(m + 1) { inf } }
    dp[0][0] = 0f

    val effBand = max(bandRadius, abs(n - m) + 1)
    for (i in 1..n) {
      val jStart = max(1, i - effBand)
      val jEnd = min(m, i + effBand)
      val a = seqA[i - 1]
      for (j in jStart..jEnd) {
        val b = seqB[j - 1]
        val spatialCost = hypot(a.x - b.x, a.y - b.y)
        val depthCost = if (hasZ) abs(a.z - b.z) else 0f
        val pinchCost = if (hasPinch) abs(a.pinchOpenness - b.pinchOpenness) else 0f
        val wristCost = if (hasWrist) abs(wrapAngleRad(a.wristAngleRad - b.wristAngleRad)) else 0f
        val velCost = if (hasVel) abs(a.velocity - b.velocity) else 0f
        val cost =
          spatialCost * 0.85f +
            depthCost * 0.08f +
            pinchCost * 0.14f +
            wristCost * 0.06f +
            velCost * 0.05f
        val bestPrev = min(dp[i - 1][j], min(dp[i][j - 1], dp[i - 1][j - 1]))
        dp[i][j] = cost + bestPrev
      }
    }

    return dp[n][m] / max(n, m).toFloat()
  }

  data class MatchResult(
    val template: CustomGestureTemplate,
    val distance: Float,
    val confidence: Float,
  )

  fun matchTemplate(
    rawTrajectory: List<NormalizedPoint>,
    templates: List<CustomGestureTemplate>,
    sensitivity: Float,
    mirrorHorizontal: Boolean = true,
  ): MatchResult? {
    val samples = rawTrajectory.map { SpatioTemporalSample(x = it.x, y = it.y) }
    return matchSpatioTemporalTemplate(samples, templates, sensitivity, mirrorHorizontal)
  }

  private fun normalized2dForTemplate(
    tpl: CustomGestureTemplate,
    mirrorHorizontal: Boolean,
  ): List<NormalizedPoint> {
    val base =
      if (tpl.points.size == RESAMPLE_COUNT) tpl.points
      else normalizeAndResample(tpl.points)
    if (base.isEmpty() || tpl.recordedMirrored == mirrorHorizontal) return base
    return base.map { NormalizedPoint(-it.x, it.y) }
  }

  private fun normalizedMultiForTemplate(
    tpl: CustomGestureTemplate,
    mirrorHorizontal: Boolean,
  ): List<SpatioTemporalSample> {
    val base =
      if (tpl.spatioTemporalSamples.size == RESAMPLE_COUNT) tpl.spatioTemporalSamples
      else normalizeSpatioTemporal(tpl.spatioTemporalSamples)
    if (base.isEmpty() || tpl.recordedMirrored == mirrorHorizontal) return base
    return base.map { s -> s.copy(x = -s.x, wristAngleRad = wrapAngleRad(-s.wristAngleRad)) }
  }

  fun matchesPrefixOfAnotherTemplate(
    rawSamples: List<SpatioTemporalSample>,
    excludeTemplateId: String,
    templates: List<CustomGestureTemplate>,
    sensitivity: Float,
    mirrorHorizontal: Boolean = true,
  ): Boolean {
    val others =
      templates.filter {
        it.enabled && it.id != excludeTemplateId && it.points.size >= 8
      }
    if (others.isEmpty() || !passesNonGestureGate(rawSamples)) return false

    val normalized2d = normalizeAndResample(rawSamples.map { NormalizedPoint(it.x, it.y) })
    if (normalized2d.isEmpty()) return false
    val maxDistThreshold = 0.40f + sensitivity.coerceIn(0f, 1f) * 0.34f

    for (other in others) {
      val other2d = normalized2dForTemplate(other, mirrorHorizontal)
      if (other2d.size < 16) continue
      // Only defer if the full trajectory does NOT already match the longer template cleanly
      val fullDist = computeDtwDistance(normalized2d, other2d)
      if (fullDist <= maxDistThreshold * 0.85f) continue

      for (prefixLen in listOf(12, 14, 16, 18)) {
        if (prefixLen >= other2d.size - 2) continue
        val prefixNorm = normalizeAndResample(other2d.take(prefixLen))
        if (prefixNorm.isNotEmpty() && computeDtwDistance(normalized2d, prefixNorm) <= maxDistThreshold * 0.92f) {
          return true
        }
      }
    }
    return false
  }

  fun matchSpatioTemporalTemplate(
    rawSamples: List<SpatioTemporalSample>,
    templates: List<CustomGestureTemplate>,
    sensitivity: Float,
    mirrorHorizontal: Boolean = true,
  ): MatchResult? {
    val active = templates.filter { it.enabled && (it.points.size >= 8 || it.spatioTemporalSamples.size >= 8) }
    if (active.isEmpty()) return null
    if (!passesNonGestureGate(rawSamples)) return null

    val rawPoints = rawSamples.map { NormalizedPoint(it.x, it.y) }
    val normalized2d = normalizeAndResample(rawPoints)
    val normalizedMulti = normalizeSpatioTemporal(rawSamples)
    if (normalized2d.isEmpty() || normalizedMulti.isEmpty()) return null

    // Sensitivity 0.2..1.0 maps to max allowed mean distance 0.42..0.72
    val maxDistThreshold = 0.40f + sensitivity.coerceIn(0f, 1f) * 0.34f

    var best: MatchResult? = null
    for (tpl in active) {
      val useMultiChannel =
        tpl.spatioTemporalSamples.isNotEmpty() &&
          rawSamples.any { it.pinchOpenness != 0.5f || it.z != 0f || it.wristAngleRad != 0f }

      val dist =
        if (useMultiChannel) {
          val normTplMulti = normalizedMultiForTemplate(tpl, mirrorHorizontal)
          if (normTplMulti.isEmpty()) continue
          // Spatial sanity check ensures articulation channels cannot mask a completely wrong 2D shape
          if (tpl.points.isNotEmpty()) {
            val normTpl2d = normalized2dForTemplate(tpl, mirrorHorizontal)
            if (normTpl2d.isNotEmpty() && computeDtwDistance(normalized2d, normTpl2d) > maxDistThreshold * 1.15f) {
              continue
            }
          }
          computeMultiFeatureDtwDistance(normalizedMulti, normTplMulti)
        } else {
          val normTpl2d = normalized2dForTemplate(tpl, mirrorHorizontal)
          if (normTpl2d.isEmpty()) continue
          computeDtwDistance(normalized2d, normTpl2d)
        }

      if (dist <= maxDistThreshold && (best == null || dist < best.distance)) {
        val conf = (1f - (dist / (maxDistThreshold * 1.35f))).coerceIn(0.60f, 0.98f)
        best = MatchResult(template = tpl, distance = dist, confidence = conf)
      }
    }
    return best
  }
}
