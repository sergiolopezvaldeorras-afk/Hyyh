package com.example.vision

import android.content.Context
import android.net.Uri
import android.os.SystemClock
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

sealed interface HandModelState {
  data object NotInstalled : HandModelState
  data class Downloading(val progress: Float) : HandModelState
  data class Ready(val sourceLabel: String, val sizeBytes: Long) : HandModelState
  data class Error(val message: String) : HandModelState
}

/**
 * Manages the MediaPipe `hand_landmarker.task` neural bundle:
 * automatically downloads from official Google Storage on first launch into app-private storage,
 * supports pre-bundled APK assets, and preserves Storage Access Framework (.task) import.
 */
object HandModelManager {
  private const val ASSET_NAME = "hand_landmarker.task"
  private val OFFICIAL_MODEL_URLS =
    listOf(
      "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
      "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    )

  private val _state = MutableStateFlow<HandModelState>(HandModelState.NotInstalled)
  val state: StateFlow<HandModelState> = _state.asStateFlow()

  private val managerScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
  private val autoCheckQueued = AtomicBoolean(false)
  private val autoDownloadTriggered = AtomicBoolean(false)
  private val transferMutex = Mutex()
  private val operationEpoch = AtomicInteger(0)
  private val activeTransferEpoch = AtomicInteger(-1)
  private val _modelGeneration = AtomicInteger(0)
  private val fileLock = Any()
  private val validationLock = Any()
  @Volatile private var activeConnection: HttpURLConnection? = null
  @Volatile private var lastAutoDownloadFailureMs = 0L
  @Volatile private var cachedValidationKey: String? = null
  @Volatile private var cachedValidationOk = false
  @Volatile private var cachedCompressedAssetSize: Long? = null

  val modelGeneration: Int
    get() = _modelGeneration.get()

  private fun localModelFile(context: Context): File {
    val dir = File(context.filesDir, "models")
    if (!dir.exists()) dir.mkdirs()
    return File(dir, ASSET_NAME)
  }

  private data class FileMetaSnapshot(
    val exists: Boolean,
    val length: Long,
    val key: String?,
    val cachedOk: Boolean?,
  )

  private fun readFileMetaAndCache(file: File): FileMetaSnapshot =
    synchronized(fileLock) {
      if (!file.exists()) {
        return@synchronized FileMetaSnapshot(false, 0L, null, false)
      }
      val length = file.length()
      if (length <= 100_000L || length > Int.MAX_VALUE.toLong()) {
        file.delete()
        cachedValidationKey = null
        cachedValidationOk = false
        return@synchronized FileMetaSnapshot(false, 0L, null, false)
      }
      val key = "${file.absolutePath}:$length:${file.lastModified()}"
      val cached = if (key == cachedValidationKey) cachedValidationOk else null
      FileMetaSnapshot(true, length, key, cached)
    }

  private fun validateLocalModelWithoutHoldingFileLock(file: File): Long? {
    val meta = readFileMetaAndCache(file)
    if (!meta.exists || meta.key == null) return null
    meta.cachedOk?.let { ok -> return if (ok) meta.length else null }

    return synchronized(validationLock) {
      val recheck = readFileMetaAndCache(file)
      if (!recheck.exists || recheck.key == null) return@synchronized null
      recheck.cachedOk?.let { ok -> return@synchronized if (ok) recheck.length else null }

      val epochBefore = operationEpoch.get()
      val valid = isValidMediaPipeTask(file)

      synchronized(fileLock) {
        if (!file.exists()) return@synchronized null
        val afterKey = "${file.absolutePath}:${file.length()}:${file.lastModified()}"
        if (afterKey != recheck.key || operationEpoch.get() != epochBefore) {
          return@synchronized null
        }
        cachedValidationKey = afterKey
        cachedValidationOk = valid
        if (valid) {
          file.length()
        } else {
          file.delete()
          cachedValidationKey = null
          cachedValidationOk = false
          null
        }
      }
    }
  }

  private fun measureCompressedAssetSize(context: Context): Long? {
    cachedCompressedAssetSize?.let { return if (it > 100_000L) it else null }
    val measured =
      runCatching {
          context.assets.open(ASSET_NAME).use { stream ->
            val buf = ByteArray(16_384)
            var total = 0L
            while (true) {
              val read = stream.read(buf)
              if (read == -1) break
              total += read
            }
            total
          }
        }
        .getOrDefault(-1L)
    if (measured > 100_000L) {
      cachedCompressedAssetSize = measured
      return measured
    }
    return null
  }

  fun refreshState(context: Context): HandModelState {
    val currentEpoch = operationEpoch.get()
    if (activeTransferEpoch.get() == currentEpoch && _state.value is HandModelState.Downloading) {
      return _state.value
    }

    val assetSize =
      runCatching { context.assets.openFd(ASSET_NAME).use { it.length } }.getOrDefault(-1L)
    if (assetSize > 100_000L) {
      val ready = HandModelState.Ready("Incluido en APK", assetSize)
      _state.value = ready
      return ready
    }
    val compressedAssetSize = measureCompressedAssetSize(context)
    if (compressedAssetSize != null) {
      val ready = HandModelState.Ready("Incluido en APK", compressedAssetSize)
      _state.value = ready
      return ready
    }

    val validatedLength = validateLocalModelWithoutHoldingFileLock(localModelFile(context))
    if (activeTransferEpoch.get() == operationEpoch.get() && _state.value is HandModelState.Downloading) {
      return _state.value
    }
    if (validatedLength != null) {
      val ready = HandModelState.Ready("Local instalado", validatedLength)
      _state.value = ready
      return ready
    }

    val current = _state.value
    if (current !is HandModelState.Downloading && current !is HandModelState.Error) {
      _state.value = HandModelState.NotInstalled
    }
    return _state.value
  }

  /**
   * Automatically triggers background download on startup if no local model exists.
   * Resets cleanly after transient failures or cancellation so retries can succeed.
   */
  fun ensureAutoDownloadStarted(
    context: Context,
    retryCooldownMs: Long = 10_000L,
  ) {
    if (!autoCheckQueued.compareAndSet(false, true)) return
    val appCtx = context.applicationContext
    managerScope.launch {
      try {
        val current = refreshState(appCtx)
        if (current is HandModelState.Ready || current is HandModelState.Downloading) return@launch
        val now = SystemClock.elapsedRealtime()
        if (
          current is HandModelState.Error &&
            lastAutoDownloadFailureMs > 0L &&
            now - lastAutoDownloadFailureMs < retryCooldownMs
        ) {
          return@launch
        }
        if (autoDownloadTriggered.compareAndSet(false, true)) {
          downloadOfficialModel(appCtx)
        }
      } finally {
        autoCheckQueued.set(false)
      }
    }
  }

  fun loadModelBuffer(context: Context): ByteBuffer? {
    runCatching {
      context.assets.openFd(ASSET_NAME).use { afd ->
        val rawLength = afd.length
        if (rawLength in 100_001L..Int.MAX_VALUE.toLong()) {
          val size = rawLength.toInt()
          FileInputStream(afd.fileDescriptor).channel.use { channel ->
            val buf = ByteBuffer.allocateDirect(size).order(ByteOrder.nativeOrder())
            channel.position(afd.startOffset)
            while (buf.hasRemaining()) {
              if (channel.read(buf) <= 0) break
            }
            if (!buf.hasRemaining()) {
              buf.rewind()
              return buf
            }
          }
        }
      }
    }

    runCatching {
      context.assets.open(ASSET_NAME).use { input ->
        val bytes = input.readBytes()
        if (bytes.size > 100_000) {
          return ByteBuffer.allocateDirect(bytes.size).apply {
            order(ByteOrder.nativeOrder())
            put(bytes)
            rewind()
          }
        }
      }
    }

    val file = localModelFile(context)
    validateLocalModelWithoutHoldingFileLock(file) ?: return null
    synchronized(fileLock) {
      if (!file.exists()) return null
      val length = file.length()
      if (length <= 100_000L || length > Int.MAX_VALUE.toLong()) return null
      val key = "${file.absolutePath}:$length:${file.lastModified()}"
      if (key == cachedValidationKey && cachedValidationOk) {
        return runCatching {
            FileInputStream(file).channel.use { channel ->
              val size = length.toInt()
              val buf = ByteBuffer.allocateDirect(size).order(ByteOrder.nativeOrder())
              while (buf.hasRemaining()) {
                if (channel.read(buf) <= 0) break
              }
              buf.flip()
              if (buf.remaining() > 100_000) buf else null
            }
          }
          .getOrNull()
      }
    }
    return null
  }

  suspend fun downloadOfficialModel(context: Context) {
    val requestEpoch = operationEpoch.get()
    transferMutex.withLock {
      if (operationEpoch.get() != requestEpoch) {
        autoDownloadTriggered.set(false)
        return
      }
      val epoch = operationEpoch.get()
      val alreadyValid =
        withContext(Dispatchers.IO) {
          val ok = validateLocalModelWithoutHoldingFileLock(localModelFile(context)) != null
          if (ok) refreshState(context)
          ok
        }
      if (alreadyValid) return
      activeTransferEpoch.set(epoch)
      _state.value = HandModelState.Downloading(0.02f)

      try {
        val result =
          withContext(Dispatchers.IO) {
            val targetFile = localModelFile(context)
            var lastError: HandModelState.Error? = null

            for (urlString in OFFICIAL_MODEL_URLS) {
              if (operationEpoch.get() != epoch) {
                return@withContext null
              }
              val tempFile = File(targetFile.parentFile, "$ASSET_NAME.$epoch.dl.tmp")
              var connection: HttpURLConnection? = null
              try {
                connection =
                  (URL(urlString).openConnection() as HttpURLConnection).apply {
                    connectTimeout = 15_000
                    readTimeout = 30_000
                    instanceFollowRedirects = true
                  }
                activeConnection = connection
                val code = connection.responseCode
                if (operationEpoch.get() != epoch) {
                  return@withContext null
                }
                if (code !in 200..299) {
                  lastError = HandModelState.Error("Error HTTP $code al descargar modelo")
                  continue
                }
                val totalBytes = connection.contentLengthLong.coerceAtLeast(7_500_000L)
                var downloaded = 0L
                connection.inputStream.use { input ->
                  FileOutputStream(tempFile).use { output ->
                    val buffer = ByteArray(16_384)
                    var read = input.read(buffer)
                    while (read != -1) {
                      coroutineContext.ensureActive()
                      if (operationEpoch.get() != epoch) {
                        tempFile.delete()
                        return@withContext null
                      }
                      output.write(buffer, 0, read)
                      downloaded += read
                      if (operationEpoch.get() == epoch) {
                        _state.value =
                          HandModelState.Downloading(
                            (downloaded.toFloat() / totalBytes).coerceIn(0.02f, 0.99f)
                          )
                      }
                      read = input.read(buffer)
                    }
                  }
                }
                if (operationEpoch.get() != epoch) {
                  tempFile.delete()
                  return@withContext null
                }
                if (tempFile.length() < 500_000L || !isValidMediaPipeTask(tempFile)) {
                  tempFile.delete()
                  lastError = HandModelState.Error("Archivo de modelo inválido o incompleto")
                  continue
                }
                if (!commitTempFile(tempFile, targetFile, expectedEpoch = epoch)) {
                  tempFile.delete()
                  if (operationEpoch.get() != epoch) {
                    return@withContext null
                  }
                  lastError = HandModelState.Error("No se pudo guardar el modelo en almacenamiento")
                  continue
                }
                return@withContext HandModelState.Ready(
                  "Auto-descargado (${targetFile.length() / 1_048_576} MB)",
                  targetFile.length(),
                )
              } catch (ce: CancellationException) {
                tempFile.delete()
                throw ce
              } catch (t: Throwable) {
                tempFile.delete()
                if (operationEpoch.get() != epoch) {
                  return@withContext null
                }
                lastError =
                  HandModelState.Error(
                    "Sin conexión o error de red: ${t.localizedMessage ?: "desconocido"}"
                  )
              } finally {
                if (activeConnection === connection) {
                  activeConnection = null
                }
                runCatching { connection?.disconnect() }
              }
            }
            lastError ?: HandModelState.Error("No se pudo descargar el modelo neuronal")
          }
        activeTransferEpoch.compareAndSet(epoch, -1)
        if (result != null && operationEpoch.get() == epoch) {
          _state.value = result
          if (result is HandModelState.Error) {
            lastAutoDownloadFailureMs = SystemClock.elapsedRealtime()
            autoDownloadTriggered.set(false)
          } else if (result is HandModelState.Ready) {
            lastAutoDownloadFailureMs = 0L
          }
        } else if (operationEpoch.get() != epoch) {
          autoDownloadTriggered.set(false)
        }
      } catch (ce: CancellationException) {
        activeTransferEpoch.compareAndSet(epoch, -1)
        autoDownloadTriggered.set(false)
        if (operationEpoch.get() == epoch) {
          refreshState(context)
        }
        throw ce
      } finally {
        activeTransferEpoch.compareAndSet(epoch, -1)
      }
    }
  }

  suspend fun importFromUri(context: Context, uri: Uri) {
    val epoch = operationEpoch.incrementAndGet()
    runCatching { activeConnection?.disconnect() }
    transferMutex.withLock {
      if (operationEpoch.get() != epoch) return
      activeTransferEpoch.set(epoch)
      _state.value = HandModelState.Downloading(0.3f)
      try {
        val result =
          withContext(Dispatchers.IO) {
            val targetFile = localModelFile(context)
            val tempFile = File(targetFile.parentFile, "$ASSET_NAME.$epoch.import.tmp")
            try {
              context.contentResolver.openInputStream(uri)?.use { input ->
                FileOutputStream(tempFile).use { output -> input.copyTo(output) }
              } ?: return@withContext HandModelState.Error("No se pudo abrir el archivo seleccionado")

              if (operationEpoch.get() != epoch) {
                tempFile.delete()
                return@withContext null
              }
              if (tempFile.length() < 100_000L || !isValidMediaPipeTask(tempFile)) {
                tempFile.delete()
                return@withContext HandModelState.Error("El archivo no es un hand_landmarker.task válido")
              }
              if (!commitTempFile(tempFile, targetFile, expectedEpoch = epoch)) {
                tempFile.delete()
                if (operationEpoch.get() != epoch) {
                  return@withContext null
                }
                return@withContext HandModelState.Error("No se pudo guardar el modelo importado")
              }
              HandModelState.Ready("Importado local", targetFile.length())
            } catch (ce: CancellationException) {
              tempFile.delete()
              throw ce
            } catch (t: Throwable) {
              tempFile.delete()
              HandModelState.Error("Error importando: ${t.localizedMessage ?: "archivo inválido"}")
            }
          }
        activeTransferEpoch.compareAndSet(epoch, -1)
        if (result != null && operationEpoch.get() == epoch) {
          _state.value = result
        }
      } catch (ce: CancellationException) {
        activeTransferEpoch.compareAndSet(epoch, -1)
        if (operationEpoch.get() == epoch) {
          refreshState(context)
        }
        throw ce
      } finally {
        activeTransferEpoch.compareAndSet(epoch, -1)
      }
    }
  }

  private fun isValidMediaPipeTask(file: File): Boolean =
    runCatching {
        if (!file.exists() || file.length() < 50_000L) return@runCatching false
        var hasValidTflite = false
        java.util.zip.ZipInputStream(file.inputStream().buffered()).use { zis ->
          val chunk = ByteArray(16_384)
          val header = ByteArray(8)
          var entry = zis.nextEntry
          while (entry != null) {
            if (entry.name.contains("..")) return@runCatching false
            if (!entry.isDirectory && entry.name.endsWith(".tflite", ignoreCase = true)) {
              var headerLen = 0
              var entryBytes = 0L
              while (true) {
                val read = zis.read(chunk)
                if (read == -1) break
                val copyLen = minOf(read, header.size - headerLen)
                if (copyLen > 0) {
                  System.arraycopy(chunk, 0, header, headerLen, copyLen)
                  headerLen += copyLen
                }
                entryBytes += read
              }
              val hasTfl3Magic =
                headerLen >= 8 &&
                  header[4] == 'T'.code.toByte() &&
                  header[5] == 'F'.code.toByte() &&
                  header[6] == 'L'.code.toByte() &&
                  header[7] == '3'.code.toByte()
              if (entryBytes >= 50_000L && hasTfl3Magic) {
                hasValidTflite = true
              }
            }
            zis.closeEntry()
            entry = zis.nextEntry
          }
        }
        hasValidTflite
      }
      .getOrDefault(false)

  private fun commitTempFile(
    tempFile: File,
    targetFile: File,
    expectedEpoch: Int,
  ): Boolean {
    synchronized(fileLock) {
      if (operationEpoch.get() != expectedEpoch) return false
      cachedValidationKey = null
      cachedValidationOk = false
      if (targetFile.exists() && !targetFile.delete()) {
        val copied =
          runCatching {
              tempFile.copyTo(targetFile, overwrite = true)
              tempFile.delete()
              true
            }
            .getOrDefault(false)
        if (copied) _modelGeneration.incrementAndGet()
        return copied
      }
      if (tempFile.renameTo(targetFile)) {
        _modelGeneration.incrementAndGet()
        return true
      }
      val copied =
        runCatching {
            tempFile.copyTo(targetFile, overwrite = true)
            tempFile.delete()
            true
          }
          .getOrDefault(false)
      if (copied) _modelGeneration.incrementAndGet()
      return copied
    }
  }

  fun deleteLocalModel(context: Context) {
    synchronized(fileLock) {
      operationEpoch.incrementAndGet()
      runCatching { activeConnection?.disconnect() }
      autoDownloadTriggered.set(false)
      lastAutoDownloadFailureMs = 0L
      cachedValidationKey = null
      cachedValidationOk = false
      val modelFile = localModelFile(context)
      modelFile.delete()
      modelFile.parentFile
        ?.listFiles()
        ?.filter { it.name.startsWith(ASSET_NAME) && it.name.endsWith(".tmp") }
        ?.forEach { it.delete() }
      _modelGeneration.incrementAndGet()
    }
    _state.value = HandModelState.NotInstalled
    refreshState(context)
  }
}
