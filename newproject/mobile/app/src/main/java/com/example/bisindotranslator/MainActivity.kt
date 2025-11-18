package com.example.bisindotranslator

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.os.Bundle
import android.util.Log
import android.widget.Button
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import okhttp3.*
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private lateinit var previewView: PreviewView
    private lateinit var resultText: TextView
    private lateinit var confidenceText: TextView
    private lateinit var toggleCameraBtn: Button

    private var cameraProvider: ProcessCameraProvider? = null
    private var imageAnalysis: ImageAnalysis? = null
    private var isCapturing = false

    private val executor = Executors.newSingleThreadExecutor()
    private val client = OkHttpClient()
    private val serverUrl = "http://192.168.1.198:5000/predict" // replace with your Flask server

    companion object {
        private const val CAMERA_PERMISSION_CODE = 100
        private const val CAPTURE_INTERVAL = 1000L // 1 second
        private const val TAG = "BISINDOTranslator"
    }

    private var lastProcessTime = 0L

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        previewView = findViewById(R.id.previewView)
        resultText = findViewById(R.id.resultText)
        confidenceText = findViewById(R.id.confidenceText)
        toggleCameraBtn = findViewById(R.id.toggleCameraBtn)

        toggleCameraBtn.setOnClickListener {
            if (isCapturing) stopCapturing() else startCapturing()
        }

        checkCameraPermission()
    }

    private fun checkCameraPermission() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            != PackageManager.PERMISSION_GRANTED
        ) {
            ActivityCompat.requestPermissions(
                this,
                arrayOf(Manifest.permission.CAMERA),
                CAMERA_PERMISSION_CODE
            )
        }
    }

    override fun onRequestPermissionsResult(
        requestCode: Int, permissions: Array<out String>, grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == CAMERA_PERMISSION_CODE) {
            if (grantResults.isNotEmpty() && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
                Toast.makeText(this, "Camera permission granted", Toast.LENGTH_SHORT).show()
            } else {
                Toast.makeText(this, "Camera permission denied", Toast.LENGTH_SHORT).show()
                toggleCameraBtn.isEnabled = false
            }
        }
    }

    private fun startCapturing() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            != PackageManager.PERMISSION_GRANTED
        ) {
            checkCameraPermission()
            return
        }

        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            try {
                cameraProvider = cameraProviderFuture.get()
                bindCameraUseCases()
                isCapturing = true
                toggleCameraBtn.text = "Stop Translation"
                resultText.text = "Processing..."
                confidenceText.text = ""
                Toast.makeText(this, "Translation started", Toast.LENGTH_SHORT).show()
            } catch (e: Exception) {
                Log.e(TAG, "Failed to start camera: ${e.message}")
                Toast.makeText(this, "Failed to start camera", Toast.LENGTH_SHORT).show()
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun bindCameraUseCases() {
        val cameraProvider = cameraProvider ?: return

        val preview = Preview.Builder().build().also {
            it.setSurfaceProvider(previewView.surfaceProvider)
        }

        imageAnalysis = ImageAnalysis.Builder()
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .build()
            .also { analysis ->
                analysis.setAnalyzer(executor) { imageProxy ->
                    processImage(imageProxy)
                }
            }

        val cameraSelector = CameraSelector.DEFAULT_BACK_CAMERA

        try {
            cameraProvider.unbindAll()
            cameraProvider.bindToLifecycle(this, cameraSelector, preview, imageAnalysis)
        } catch (exc: Exception) {
            Log.e(TAG, "Use case binding failed", exc)
        }
    }

    private fun processImage(imageProxy: ImageProxy) {
        val currentTime = System.currentTimeMillis()
        if (currentTime - lastProcessTime < CAPTURE_INTERVAL) {
            imageProxy.close()
            return
        }
        lastProcessTime = currentTime

        try {
            val bitmap = imageProxy.toBitmap()
            if (bitmap != null) {
                sendImageToServer(bitmap)
            } else {
                Log.e(TAG, "Failed to convert image to bitmap")
            }
        } catch (e: Exception) {
            Log.e(TAG, "Failed to process image: ${e.message}", e)
        } finally {
            imageProxy.close()
        }
    }

    private fun ImageProxy.toBitmap(): Bitmap? {
        return try {
            val yBuffer = planes[0].buffer
            val uBuffer = planes[1].buffer
            val vBuffer = planes[2].buffer

            val ySize = yBuffer.remaining()
            val uSize = uBuffer.remaining()
            val vSize = vBuffer.remaining()

            val nv21 = ByteArray(ySize + uSize + vSize)

            // Copy Y plane
            yBuffer.get(nv21, 0, ySize)

            // Copy UV planes - properly interleaved
            val uvPixelStride = planes[1].pixelStride
            val uvRowStride = planes[1].rowStride

            var pos = ySize
            for (row in 0 until height / 2) {
                for (col in 0 until width / 2) {
                    val uvIndex = row * uvRowStride + col * uvPixelStride
                    nv21[pos++] = vBuffer[uvIndex]  // V
                    nv21[pos++] = uBuffer[uvIndex]  // U
                }
            }

            val yuvImage = YuvImage(nv21, ImageFormat.NV21, width, height, null)
            val out = ByteArrayOutputStream()
            yuvImage.compressToJpeg(Rect(0, 0, width, height), 90, out)
            val imageBytes = out.toByteArray()

            BitmapFactory.decodeByteArray(imageBytes, 0, imageBytes.size)
        } catch (e: Exception) {
            Log.e(TAG, "Error converting ImageProxy to Bitmap: ${e.message}", e)
            null
        }
    }

    private fun stopCapturing() {
        imageAnalysis?.clearAnalyzer()
        cameraProvider?.unbindAll()
        isCapturing = false
        toggleCameraBtn.text = "Start Translation"
        resultText.text = "Translation stopped"
        confidenceText.text = ""
    }

    private fun sendImageToServer(bitmap: Bitmap) {
        executor.execute {
            try {
                // Verify bitmap is valid
                if (bitmap.width == 0 || bitmap.height == 0) {
                    Log.e(TAG, "Invalid bitmap dimensions: ${bitmap.width}x${bitmap.height}")
                    return@execute
                }

                val stream = ByteArrayOutputStream()
                // Reduce quality to 80 for faster upload
                val compressed = bitmap.compress(Bitmap.CompressFormat.JPEG, 80, stream)

                if (!compressed) {
                    Log.e(TAG, "Failed to compress bitmap")
                    return@execute
                }

                val imageBytes = stream.toByteArray()

                if (imageBytes.isEmpty()) {
                    Log.e(TAG, "Image bytes array is empty")
                    return@execute
                }

                Log.d(TAG, "✓ Image size: ${imageBytes.size} bytes")
                Log.d(TAG, "✓ Bitmap dimensions: ${bitmap.width}x${bitmap.height}")

                // Convert to Base64
                val imageBase64 = android.util.Base64.encodeToString(imageBytes, android.util.Base64.NO_WRAP)

                if (imageBase64.isEmpty()) {
                    Log.e(TAG, "Base64 encoding failed")
                    return@execute
                }

                Log.d(TAG, "✓ Base64 length: ${imageBase64.length}")
                Log.d(TAG, "✓ Base64 starts with: ${imageBase64.take(20)}...")

                val dataUrl = "data:image/jpeg;base64,$imageBase64"
                val payload = JSONObject().apply {
                    put("image_data", dataUrl)
                }

                val payloadString = payload.toString()
                Log.d(TAG, "✓ Payload size: ${payloadString.length} bytes")
                Log.d(TAG, "→ Sending request to $serverUrl")

                val requestBody = payload.toString().toRequestBody("application/json".toMediaType())
                val request = Request.Builder()
                    .url(serverUrl)
                    .post(requestBody)
                    .build()

                client.newCall(request).execute().use { response ->
                    Log.d(TAG, "Response code: ${response.code}")

                    if (!response.isSuccessful) {
                        Log.e(TAG, "Failed to send image: ${response.code}")
                        runOnUiThread {
                            Toast.makeText(this, "Server error: ${response.code}", Toast.LENGTH_SHORT).show()
                        }
                        return@execute
                    }

                    val responseBody = response.body?.string()
                    Log.d(TAG, "Response body: $responseBody")

                    responseBody?.let {
                        val jsonResponse = JSONObject(it)
                        runOnUiThread { handlePredictionResponse(jsonResponse) }
                    }
                }
            } catch (e: Exception) {
                Log.e(TAG, "Error sending image to server: ${e.message}", e)
                runOnUiThread {
                    Toast.makeText(this, "Network error: ${e.message}", Toast.LENGTH_SHORT).show()
                }
            }
        }
    }

    private fun handlePredictionResponse(response: JSONObject) {
        try {
            if (response.getBoolean("success")) {
                val predictions = response.getJSONArray("predictions")
                if (predictions.length() > 0) {
                    val topPrediction = predictions.getJSONObject(0)
                    val label = topPrediction.getString("label")
                    val confidence = topPrediction.getDouble("confidence")
                    val confidencePercent = (confidence * 100).toInt()

                    resultText.text = "Letter: $label"
                    confidenceText.text = "Confidence: $confidencePercent%"
                } else {
                    resultText.text = "No sign detected"
                    confidenceText.text = ""
                }
            } else {
                val error = response.optString("error", "Unknown error")
                resultText.text = "Prediction failed"
                confidenceText.text = error
                Log.e(TAG, "Prediction failed: $error")
            }
        } catch (e: Exception) {
            Log.e(TAG, "Error parsing response: ${e.message}", e)
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        stopCapturing()
        executor.shutdown()
    }
}