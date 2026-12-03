package com.example.service

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.res.Configuration
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PixelFormat
import android.graphics.Rect
import android.hardware.display.DisplayManager
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.provider.Settings
import android.text.TextUtils
import android.util.DisplayMetrics
import android.view.Display
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.view.accessibility.AccessibilityEvent
import com.example.model.DeviceAction
import com.example.model.PointerMode
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlin.math.hypot
import kotlin.math.roundToInt

class GestureControlAccessibilityService : AccessibilityService() {

  companion object {
    private const val DRAG_KEEPALIVE_DELAY_MS = 85L
    private const val DRAG_KEEPALIVE_DURATION_MS = 35L
    private const val MAX_CONTINUOUS_DRAG_MS = 52_000L

    private val _isConnected = MutableStateFlow(false)
    val isConnected: StateFlow<Boolean> = _isConnected.asStateFlow()

    @Volatile
    var instance: GestureControlAccessibilityService? = null
      private set

    @Volatile
    var onDragCancelledListener: (() -> Unit)? = null

    fun isServiceEnabledInSettings(context: Context): Boolean {
      val expectedComponent =
        ComponentName(context, GestureControlAccessibilityService::class.java).flattenToString()
      val enabledServices =
        Settings.Secure.getString(
          context.contentResolver,
          Settings.Secure.ENABLED_ACCESSIBILITY_SERVICES,
        ) ?: return false
      val splitter = TextUtils.SimpleStringSplitter(':')
      splitter.setString(enabledServices)
      while (splitter.hasNext()) {
        val service = splitter.next()
        if (service.equals(expectedComponent, ignoreCase = true)) {
          return true
        }
      }
      return false
    }
  }

  private val mainHandler = Handler(Looper.getMainLooper())
  private val pointerUiLock = Any()
  private var pendingPointerRunnable: Runnable? = null
  @Volatile private var windowManager: WindowManager? = null
  @Volatile private var cachedScreenBoundsPx: Rect? = null
  private var cursorView: AirCursorOverlayView? = null
  private var cursorLayoutParams: WindowManager.LayoutParams? = null
  private var isCursorAttached = false
  @Volatile private var lastCursorNormalizedX = 0.5f
  @Volatile private var lastCursorNormalizedY = 0.5f

  // Continuous pointer drag state (must be accessed on mainHandler)
  private var dragSessionSeq = 0L
  private var activeDragSessionId = 0L
  private var dragSessionStartMs = 0L
  private var isDragSessionActive = false
  private var isDragSegmentInFlight = false
  private var pendingDragEnd = false
  private var activeDragStroke: GestureDescription.StrokeDescription? = null
  private var lastDragPxX = 0f
  private var lastDragPxY = 0f
  private var queuedDragPxX: Float? = null
  private var queuedDragPxY: Float? = null
  private val dragKeepaliveRunnable = Runnable {
    if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) return@Runnable
    if (instance == null) {
      resetDragState(notifyListener = true)
      return@Runnable
    }
    if (!isDragSessionActive || isDragSegmentInFlight || pendingDragEnd) {
      return@Runnable
    }
    val sessionId = activeDragSessionId
    if (SystemClock.uptimeMillis() - dragSessionStartMs >= MAX_CONTINUOUS_DRAG_MS) {
      finishDragStroke(lastDragPxX, lastDragPxY, sessionId, notifyCancelled = true)
      return@Runnable
    }
    val prevStroke = activeDragStroke ?: return@Runnable
    val path = Path().apply { moveTo(lastDragPxX, lastDragPxY) }
    val keepaliveStroke =
      runCatching { prevStroke.continueStroke(path, 0L, DRAG_KEEPALIVE_DURATION_MS, true) }
        .getOrElse {
          resetDragState(notifyListener = true)
          return@Runnable
        }
    dispatchDragSegment(keepaliveStroke, lastDragPxX, lastDragPxY, sessionId)
  }

  override fun onServiceConnected() {
    super.onServiceConnected()
    windowManager = getSystemService(WindowManager::class.java)
    cachedScreenBoundsPx = getScreenBoundsPx()
    instance = this
    _isConnected.value = true
  }

  override fun onConfigurationChanged(newConfig: Configuration) {
    super.onConfigurationChanged(newConfig)
    cachedScreenBoundsPx = null
    val bounds = getScreenBoundsPx()
    cachedScreenBoundsPx = bounds
    val view = cursorView
    val lp = cursorLayoutParams
    if (view != null && lp != null && isCursorAttached) {
      val density = resources.displayMetrics.density
      val cursorSizePx = (48f * density).roundToInt().coerceAtLeast(64)
      val halfSize = cursorSizePx / 2
      val targetX = (lastCursorNormalizedX.coerceIn(0.01f, 0.99f) * bounds.width()).roundToInt()
      val targetY = (lastCursorNormalizedY.coerceIn(0.01f, 0.99f) * bounds.height()).roundToInt()
      val nextX = targetX - halfSize
      val nextY = targetY - halfSize
      if (
        lp.width != cursorSizePx ||
          lp.height != cursorSizePx ||
          lp.x != nextX ||
          lp.y != nextY
      ) {
        lp.width = cursorSizePx
        lp.height = cursorSizePx
        lp.x = nextX
        lp.y = nextY
        runCatching { windowManager?.updateViewLayout(view, lp) }
      }
    }
  }

  override fun onAccessibilityEvent(event: AccessibilityEvent?) {
    // Only inspect packageName on window switches for AppProfileMonitor; never read screen text.
    if (event?.eventType == AccessibilityEvent.TYPE_WINDOW_STATE_CHANGED) {
      AppProfileMonitor.onForegroundPackageChanged(event.packageName?.toString())
    }
  }

  override fun onInterrupt() {
    mainHandler.post {
      resetDragState(notifyListener = true)
      removeCursorOverlay()
    }
  }

  override fun onUnbind(intent: Intent?): Boolean {
    cleanupOnTeardown()
    return super.onUnbind(intent)
  }

  override fun onDestroy() {
    cleanupOnTeardown()
    super.onDestroy()
  }

  private fun cleanupOnTeardown() {
    instance = null
    _isConnected.value = false
    synchronized(pointerUiLock) {
      pendingPointerRunnable = null
    }
    mainHandler.removeCallbacksAndMessages(null)
    val clearBlock = {
      val hadActiveDrag = isDragSessionActive || isDragSegmentInFlight || pendingDragEnd
      val prevStroke = activeDragStroke
      val liftX = lastDragPxX
      val liftY = lastDragPxY
      resetDragState(notifyListener = false)
      if (
        hadActiveDrag &&
          prevStroke != null &&
          Build.VERSION.SDK_INT >= Build.VERSION_CODES.O
      ) {
        runCatching {
          val liftPath = Path().apply { moveTo(liftX, liftY) }
          val finalStroke = prevStroke.continueStroke(liftPath, 0L, 12L, false)
          dispatchGesture(GestureDescription.Builder().addStroke(finalStroke).build(), null, mainHandler)
        }
      }
      if (hadActiveDrag) {
        onDragCancelledListener?.invoke()
      }
      removeCursorOverlay()
      cursorView = null
      cursorLayoutParams = null
    }
    if (Looper.myLooper() == Looper.getMainLooper()) {
      clearBlock()
    } else {
      mainHandler.post(clearBlock)
    }
  }

  fun executeAction(action: DeviceAction): Boolean {
    return when (action) {
      DeviceAction.GLOBAL_BACK -> performGlobalAction(GLOBAL_ACTION_BACK)
      DeviceAction.GLOBAL_HOME -> performGlobalAction(GLOBAL_ACTION_HOME)
      DeviceAction.GLOBAL_RECENTS -> performGlobalAction(GLOBAL_ACTION_RECENTS)
      DeviceAction.GLOBAL_NOTIFICATIONS -> performGlobalAction(GLOBAL_ACTION_NOTIFICATIONS)
      DeviceAction.GLOBAL_QUICK_SETTINGS -> performGlobalAction(GLOBAL_ACTION_QUICK_SETTINGS)
      DeviceAction.GLOBAL_LOCK_SCREEN -> {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
          performGlobalAction(GLOBAL_ACTION_LOCK_SCREEN)
        } else {
          false
        }
      }
      DeviceAction.GLOBAL_SCREENSHOT -> {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
          performGlobalAction(GLOBAL_ACTION_TAKE_SCREENSHOT)
        } else {
          false
        }
      }
      DeviceAction.TOUCH_SCROLL_DOWN -> dispatchSwipe(SwipeDirection.UP_TO_SCROLL_DOWN)
      DeviceAction.TOUCH_SCROLL_UP -> dispatchSwipe(SwipeDirection.DOWN_TO_SCROLL_UP)
      DeviceAction.TOUCH_SWIPE_LEFT -> dispatchSwipe(SwipeDirection.RIGHT_TO_LEFT)
      DeviceAction.TOUCH_SWIPE_RIGHT -> dispatchSwipe(SwipeDirection.LEFT_TO_RIGHT)
      DeviceAction.TOUCH_CENTER_TAP -> dispatchTapAt(0.5f, 0.5f)
      else -> false
    }
  }

  /**
   * Updates the non-touchable system-wide floating air cursor overlay (`TYPE_ACCESSIBILITY_OVERLAY`).
   * Automatically hides when [normalizedX] or [normalizedY] is null or [pointerMode] is OFF.
   */
  fun updateFloatingPointer(
    normalizedX: Float?,
    normalizedY: Float?,
    pointerMode: PointerMode,
    isPinching: Boolean,
    isDragging: Boolean,
  ) {
    val task = Runnable {
      if (
        instance == null ||
          normalizedX == null ||
          normalizedY == null ||
          pointerMode == PointerMode.OFF
      ) {
        removeCursorOverlay()
        return@Runnable
      }

      val wm = windowManager ?: (getSystemService(WindowManager::class.java).also { windowManager = it })
        ?: return@Runnable
      val clampedNormX = normalizedX.coerceIn(0.01f, 0.99f)
      val clampedNormY = normalizedY.coerceIn(0.01f, 0.99f)
      lastCursorNormalizedX = clampedNormX
      lastCursorNormalizedY = clampedNormY
      val bounds = getScreenBoundsPx()
      val targetX = (clampedNormX * bounds.width()).roundToInt()
      val targetY = (clampedNormY * bounds.height()).roundToInt()

      val density = resources.displayMetrics.density
      val cursorSizePx = (48f * density).roundToInt().coerceAtLeast(64)
      val halfSize = cursorSizePx / 2

      val view =
        cursorView
          ?: AirCursorOverlayView(this).also {
            cursorView = it
          }
      view.updateVisualState(pointerMode, isPinching, isDragging)

      val lp =
        (cursorLayoutParams
          ?: WindowManager.LayoutParams(
              cursorSizePx,
              cursorSizePx,
              WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY,
              WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
                WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or
                WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
              PixelFormat.TRANSLUCENT,
            )
            .apply {
              gravity = Gravity.TOP or Gravity.START
              if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                layoutInDisplayCutoutMode =
                  WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES
              }
              if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                fitInsetsTypes = 0
              }
              cursorLayoutParams = this
            })

      val nextX = targetX - halfSize
      val nextY = targetY - halfSize

      if (!isCursorAttached) {
        lp.width = cursorSizePx
        lp.height = cursorSizePx
        lp.x = nextX
        lp.y = nextY
        runCatching {
          wm.addView(view, lp)
          isCursorAttached = true
        }
      } else if (
        lp.x != nextX ||
          lp.y != nextY ||
          lp.width != cursorSizePx ||
          lp.height != cursorSizePx
      ) {
        lp.width = cursorSizePx
        lp.height = cursorSizePx
        lp.x = nextX
        lp.y = nextY
        runCatching { wm.updateViewLayout(view, lp) }
      }
    }
    synchronized(pointerUiLock) {
      pendingPointerRunnable?.let { mainHandler.removeCallbacks(it) }
      pendingPointerRunnable = task
      mainHandler.post(task)
    }
  }

  fun pulseFloatingPointerClick() {
    if (Looper.myLooper() == Looper.getMainLooper()) {
      cursorView?.triggerClickPulse()
    } else {
      mainHandler.post { cursorView?.triggerClickPulse() }
    }
  }

  fun dispatchTapAt(normalizedX: Float, normalizedY: Float): Boolean {
    val bounds = getScreenBoundsPx()
    val width = bounds.width().toFloat().coerceAtLeast(320f)
    val height = bounds.height().toFloat().coerceAtLeast(480f)
    val x = (normalizedX.coerceIn(0.02f, 0.98f)) * width
    val y = (normalizedY.coerceIn(0.02f, 0.98f)) * height
    val path = Path().apply { moveTo(x, y) }
    val stroke = GestureDescription.StrokeDescription(path, 0L, 55L)
    val gesture = GestureDescription.Builder().addStroke(stroke).build()
    pulseFloatingPointerClick()
    return dispatchGesture(gesture, null, mainHandler)
  }

  fun startPointerDrag(
    normalizedX: Float,
    normalizedY: Float,
    onResult: ((Boolean) -> Unit)? = null,
  ) {
    if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) {
      onResult?.invoke(false)
      return
    }
    val task = {
      if (instance == null) {
        resetDragState(notifyListener = true)
        onResult?.invoke(false)
      } else {
        val (px, py) = normToScreenPx(normalizedX, normalizedY)
        resetDragState(notifyListener = false)
        val sessionId = ++dragSessionSeq
        activeDragSessionId = sessionId
        dragSessionStartMs = SystemClock.uptimeMillis()
        isDragSessionActive = true
        lastDragPxX = px
        lastDragPxY = py
        val path = Path().apply { moveTo(px, py) }
        val stroke = GestureDescription.StrokeDescription(path, 0L, 35L, true)
        val accepted = dispatchDragSegment(stroke, px, py, sessionId)
        onResult?.invoke(accepted)
      }
    }
    if (Looper.myLooper() == Looper.getMainLooper()) {
      task()
    } else {
      mainHandler.post { task() }
    }
  }

  fun movePointerDrag(normalizedX: Float, normalizedY: Float) {
    if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) return
    mainHandler.post {
      if (instance == null) {
        resetDragState(notifyListener = true)
        return@post
      }
      if (!isDragSessionActive) return@post
      if (SystemClock.uptimeMillis() - dragSessionStartMs >= MAX_CONTINUOUS_DRAG_MS) {
        finishDragStroke(lastDragPxX, lastDragPxY, activeDragSessionId, notifyCancelled = true)
        return@post
      }
      val (px, py) = normToScreenPx(normalizedX, normalizedY)
      if (isDragSegmentInFlight) {
        queuedDragPxX = px
        queuedDragPxY = py
        return@post
      }
      val dist = hypot(px - lastDragPxX, py - lastDragPxY)
      if (dist < 3f) return@post
      val prevStroke = activeDragStroke ?: return@post
      val sessionId = activeDragSessionId
      mainHandler.removeCallbacks(dragKeepaliveRunnable)
      val path =
        Path().apply {
          moveTo(lastDragPxX, lastDragPxY)
          lineTo(px, py)
        }
      val nextStroke =
        runCatching { prevStroke.continueStroke(path, 0L, 40L, true) }
          .getOrElse {
            resetDragState(notifyListener = true)
            return@post
          }
      dispatchDragSegment(nextStroke, px, py, sessionId)
    }
  }

  fun endPointerDrag(normalizedX: Float, normalizedY: Float) {
    if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) return
    mainHandler.post {
      if (instance == null) {
        resetDragState(notifyListener = true)
        return@post
      }
      if (!isDragSessionActive) return@post
      mainHandler.removeCallbacks(dragKeepaliveRunnable)
      val (px, py) = normToScreenPx(normalizedX, normalizedY)
      queuedDragPxX = px
      queuedDragPxY = py
      if (isDragSegmentInFlight) {
        pendingDragEnd = true
        return@post
      }
      finishDragStroke(px, py, activeDragSessionId)
    }
  }

  private fun dispatchDragSegment(
    stroke: GestureDescription.StrokeDescription,
    endPxX: Float,
    endPxY: Float,
    sessionId: Long,
  ): Boolean {
    if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) return false
    if (sessionId != activeDragSessionId) return false
    mainHandler.removeCallbacks(dragKeepaliveRunnable)
    activeDragStroke = stroke
    lastDragPxX = endPxX
    lastDragPxY = endPxY
    isDragSegmentInFlight = true

    val gesture = GestureDescription.Builder().addStroke(stroke).build()
    val accepted =
      dispatchGesture(
        gesture,
        object : GestureResultCallback() {
          override fun onCompleted(gestureDescription: GestureDescription?) {
            if (sessionId != activeDragSessionId) return
            isDragSegmentInFlight = false
            if (!isDragSessionActive) {
              resetDragState(notifyListener = false)
              return
            }
            val qx = queuedDragPxX ?: lastDragPxX
            val qy = queuedDragPxY ?: lastDragPxY
            queuedDragPxX = null
            queuedDragPxY = null

            if (pendingDragEnd) {
              finishDragStroke(qx, qy, sessionId)
            } else if (SystemClock.uptimeMillis() - dragSessionStartMs >= MAX_CONTINUOUS_DRAG_MS) {
              finishDragStroke(qx, qy, sessionId, notifyCancelled = true)
            } else if (hypot(qx - lastDragPxX, qy - lastDragPxY) >= 3f) {
              val prev = activeDragStroke ?: return
              val path =
                Path().apply {
                  moveTo(lastDragPxX, lastDragPxY)
                  lineTo(qx, qy)
                }
              val nextStroke =
                runCatching { prev.continueStroke(path, 0L, 40L, true) }
                  .getOrElse {
                    resetDragState(notifyListener = true)
                    return
                  }
              dispatchDragSegment(nextStroke, qx, qy, sessionId)
            } else {
              // Keep the Android accessibility touch gesture alive while pointer holds steady.
              mainHandler.removeCallbacks(dragKeepaliveRunnable)
              mainHandler.postDelayed(dragKeepaliveRunnable, DRAG_KEEPALIVE_DELAY_MS)
            }
          }

          override fun onCancelled(gestureDescription: GestureDescription?) {
            if (sessionId != activeDragSessionId) return
            resetDragState(notifyListener = true)
          }
        },
        mainHandler,
      )
    if (!accepted) {
      resetDragState(notifyListener = true)
    }
    return accepted
  }

  private fun finishDragStroke(
    endPxX: Float,
    endPxY: Float,
    sessionId: Long,
    notifyCancelled: Boolean = false,
  ) {
    if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) {
      resetDragState(notifyListener = notifyCancelled)
      return
    }
    if (sessionId != activeDragSessionId) return
    mainHandler.removeCallbacks(dragKeepaliveRunnable)
    val prev = activeDragStroke
    activeDragSessionId = 0L
    dragSessionStartMs = 0L
    isDragSessionActive = false
    pendingDragEnd = false
    activeDragStroke = null
    isDragSegmentInFlight = false
    if (prev != null) {
      val path =
        Path().apply {
          moveTo(lastDragPxX, lastDragPxY)
          lineTo(endPxX, endPxY)
        }
      runCatching {
        val finalStroke = prev.continueStroke(path, 0L, 24L, false)
        dispatchGesture(
          GestureDescription.Builder().addStroke(finalStroke).build(),
          object : GestureResultCallback() {
            override fun onCompleted(gestureDescription: GestureDescription?) = Unit

            override fun onCancelled(gestureDescription: GestureDescription?) = Unit
          },
          mainHandler,
        )
      }
    }
    if (notifyCancelled) {
      onDragCancelledListener?.invoke()
    }
  }

  private fun resetDragState(notifyListener: Boolean = false) {
    mainHandler.removeCallbacks(dragKeepaliveRunnable)
    val wasActive = isDragSessionActive || isDragSegmentInFlight || pendingDragEnd
    activeDragSessionId = 0L
    dragSessionStartMs = 0L
    isDragSessionActive = false
    isDragSegmentInFlight = false
    pendingDragEnd = false
    activeDragStroke = null
    queuedDragPxX = null
    queuedDragPxY = null
    if (notifyListener && wasActive) {
      onDragCancelledListener?.invoke()
    }
  }

  @androidx.annotation.VisibleForTesting
  internal fun simulateActiveDragForTest() {
    activeDragSessionId = ++dragSessionSeq
    dragSessionStartMs = SystemClock.uptimeMillis()
    isDragSessionActive = true
    isDragSegmentInFlight = true
  }

  @androidx.annotation.VisibleForTesting
  internal fun scheduleKeepaliveForTest(
    stroke: GestureDescription.StrokeDescription,
    elapsedDurationMs: Long = 0L,
  ) {
    activeDragSessionId = ++dragSessionSeq
    dragSessionStartMs = SystemClock.uptimeMillis() - elapsedDurationMs
    isDragSessionActive = true
    isDragSegmentInFlight = false
    pendingDragEnd = false
    activeDragStroke = stroke
    lastDragPxX = 120f
    lastDragPxY = 240f
    mainHandler.removeCallbacks(dragKeepaliveRunnable)
    mainHandler.postDelayed(dragKeepaliveRunnable, DRAG_KEEPALIVE_DELAY_MS)
  }

  @androidx.annotation.VisibleForTesting
  internal fun onServiceConnectedForTest() = onServiceConnected()

  @androidx.annotation.VisibleForTesting
  internal fun isDragSessionActiveForTest(): Boolean = isDragSessionActive

  private fun normToScreenPx(normalizedX: Float, normalizedY: Float): Pair<Float, Float> {
    val bounds = getScreenBoundsPx()
    val w = bounds.width().toFloat().coerceAtLeast(320f)
    val h = bounds.height().toFloat().coerceAtLeast(480f)
    return (normalizedX.coerceIn(0.02f, 0.98f) * w) to (normalizedY.coerceIn(0.02f, 0.98f) * h)
  }

  private fun getScreenBoundsPx(): Rect {
    val wm = windowManager ?: (getSystemService(WindowManager::class.java).also { windowManager = it })
    if (wm != null && Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
      return wm.maximumWindowMetrics.bounds.also { cachedScreenBoundsPx = it }
    }
    val displayManager = getSystemService(DisplayManager::class.java)
    val defaultDisplay = displayManager?.getDisplay(Display.DEFAULT_DISPLAY)
    if (defaultDisplay != null) {
      val dm = DisplayMetrics()
      @Suppress("DEPRECATION")
      defaultDisplay.getRealMetrics(dm)
      if (dm.widthPixels > 0 && dm.heightPixels > 0) {
        return Rect(0, 0, dm.widthPixels, dm.heightPixels).also { cachedScreenBoundsPx = it }
      }
    }
    if (Looper.myLooper() == Looper.getMainLooper()) {
      val dm = DisplayMetrics()
      @Suppress("DEPRECATION")
      wm?.defaultDisplay?.getRealMetrics(dm)
      if (dm.widthPixels > 0 && dm.heightPixels > 0) {
        return Rect(0, 0, dm.widthPixels, dm.heightPixels).also { cachedScreenBoundsPx = it }
      }
    } else {
      cachedScreenBoundsPx?.let { return it }
    }
    val resDm = resources.displayMetrics
    if (resDm.widthPixels > 0 && resDm.heightPixels > 0) {
      return Rect(0, 0, resDm.widthPixels, resDm.heightPixels)
    }
    val sysDm = android.content.res.Resources.getSystem().displayMetrics
    return Rect(0, 0, sysDm.widthPixels.coerceAtLeast(1080), sysDm.heightPixels.coerceAtLeast(1920))
  }

  private fun removeCursorOverlay() {
    val view = cursorView
    if (view != null && isCursorAttached) {
      runCatching { windowManager?.removeViewImmediate(view) }
    }
    isCursorAttached = false
  }

  private enum class SwipeDirection {
    UP_TO_SCROLL_DOWN,
    DOWN_TO_SCROLL_UP,
    RIGHT_TO_LEFT,
    LEFT_TO_RIGHT,
  }

  private fun dispatchSwipe(direction: SwipeDirection): Boolean {
    val bounds = getScreenBoundsPx()
    val width = bounds.width().toFloat().coerceAtLeast(320f)
    val height = bounds.height().toFloat().coerceAtLeast(480f)
    val cx = width * 0.5f
    val cy = height * 0.5f

    val path = Path()
    when (direction) {
      SwipeDirection.UP_TO_SCROLL_DOWN -> {
        path.moveTo(cx, height * 0.72f)
        path.lineTo(cx, height * 0.28f)
      }
      SwipeDirection.DOWN_TO_SCROLL_UP -> {
        path.moveTo(cx, height * 0.30f)
        path.lineTo(cx, height * 0.74f)
      }
      SwipeDirection.RIGHT_TO_LEFT -> {
        path.moveTo(width * 0.82f, cy)
        path.lineTo(width * 0.18f, cy)
      }
      SwipeDirection.LEFT_TO_RIGHT -> {
        path.moveTo(width * 0.18f, cy)
        path.lineTo(width * 0.82f, cy)
      }
    }

    val stroke = GestureDescription.StrokeDescription(path, 0L, 260L)
    val gesture = GestureDescription.Builder().addStroke(stroke).build()
    return dispatchGesture(gesture, null, mainHandler)
  }

  private class AirCursorOverlayView(context: Context) : View(context) {
    private var mode: PointerMode = PointerMode.HAND_POINTER
    private var pinching = false
    private var dragging = false
    private var pulseScale = 1f
    private val pulseResetRunnable = Runnable {
      pulseScale = 1f
      invalidate()
    }

    private val haloPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val ringPaint =
      Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 3f * resources.displayMetrics.density
      }
    private val corePaint =
      Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = Color.WHITE
      }

    fun updateVisualState(pointerMode: PointerMode, isPinching: Boolean, isDragging: Boolean) {
      if (mode != pointerMode || pinching != isPinching || dragging != isDragging) {
        mode = pointerMode
        pinching = isPinching
        dragging = isDragging
        invalidate()
      }
    }

    fun triggerClickPulse() {
      removeCallbacks(pulseResetRunnable)
      pulseScale = 1.45f
      invalidate()
      postDelayed(pulseResetRunnable, 140L)
    }

    override fun onDetachedFromWindow() {
      removeCallbacks(pulseResetRunnable)
      pulseScale = 1f
      super.onDetachedFromWindow()
    }

    override fun onDraw(canvas: Canvas) {
      super.onDraw(canvas)
      val cx = width * 0.5f
      val cy = height * 0.5f
      val baseColor =
        when {
          dragging -> Color.rgb(16, 232, 138)
          pinching -> Color.rgb(255, 196, 46)
          mode == PointerMode.HEAD_POINTER -> Color.rgb(255, 179, 0)
          mode == PointerMode.HEAD_HAND_FUSION -> Color.rgb(56, 189, 248)
          else -> Color.rgb(34, 211, 238)
        }
      val radius = (minOf(width, height) * 0.30f * pulseScale).coerceAtMost(minOf(width, height) * 0.44f)
      haloPaint.color =
        Color.argb(if (dragging) 95 else 60, Color.red(baseColor), Color.green(baseColor), Color.blue(baseColor))
      ringPaint.color = baseColor

      canvas.drawCircle(cx, cy, radius, haloPaint)
      canvas.drawCircle(cx, cy, radius, ringPaint)
      canvas.drawCircle(cx, cy, 4f * resources.displayMetrics.density, corePaint)
    }
  }
}
