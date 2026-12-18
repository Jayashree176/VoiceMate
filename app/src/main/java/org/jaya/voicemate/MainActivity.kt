package org.jaya.voicemate

import android.Manifest
import android.app.role.RoleManager
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.media.AudioManager
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.location.Address
import android.location.Geocoder
import android.location.LocationManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.speech.tts.TextToSpeech
import android.telecom.TelecomManager
import android.util.Log
import android.util.Base64
import android.view.KeyEvent
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.*
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.collectIsPressedAsState
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.material3.adaptive.navigationsuite.NavigationSuiteScaffold
import androidx.compose.runtime.*
import androidx.compose.runtime.getValue
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import okhttp3.*
import okhttp3.MediaType.Companion.toMediaTypeOrNull
import okhttp3.RequestBody.Companion.toRequestBody
import org.jaya.voicemate.ui.theme.VoiceMateTheme
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.IOException
import java.text.SimpleDateFormat
import java.util.*
import kotlinx.coroutines.delay

// --- Data Models ---
data class UserProfile(
    val name: String = "",
    val dob: String = "",
    val mobile: String = "",
    val address: String = "",
    val bloodGroup: String = "",
    val emergencyContactName: String = "",
    val emergencyContactPhone: String = "",
    val allergies: String = "",
    val imageUri: String? = null
)

data class ChatMessage(
    val text: String,
    val isUser: Boolean,
    val timestamp: Long = System.currentTimeMillis()
)

data class FaceApiResult(
    val speech: String,
    val recognized: Boolean = false,
    val friendId: String = ""
)

data class VoiceActionResult(
    val speech: String,
    val intent: String = "",
    val target: String = ""
)

data class FriendContact(
    val id: String,
    val name: String,
    val relation: String,
    val contactNumber: String,
    val imageBase64: String = ""
)

private val VOICEMATE_SERVER_BASE_URL = BuildConfig.VOICEMATE_SERVER_BASE_URL

class MainActivity : ComponentActivity() {
    private var speechRecognizer: SpeechRecognizer? = null
    private var tts: TextToSpeech? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()

        tts = TextToSpeech(this) { status ->
            if (status != TextToSpeech.SUCCESS) Log.e("TTS", "Initialization failed")
        }

        setContent {
            VoiceMateTheme {
                VoiceMateApp(
                    onStartListening = { onResult, onStatus -> startListening(onResult, onStatus) },
                    speak = { text -> tts?.speak(text, TextToSpeech.QUEUE_FLUSH, null, null) }
                )
            }
        }
    }

    private fun startListening(onResult: (String) -> Unit, onStatus: (String) -> Unit) {
        if (!SpeechRecognizer.isRecognitionAvailable(this)) {
            onStatus("Speech recognition is unavailable. Install or enable Google Speech Services.")
            return
        }

        speechRecognizer?.destroy()
        speechRecognizer = SpeechRecognizer.createSpeechRecognizer(this)
        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, false)
            putExtra(RecognizerIntent.EXTRA_PROMPT, "Speak to VoiceMate")
        }

        speechRecognizer?.setRecognitionListener(object : RecognitionListener {
            override fun onResults(results: Bundle?) {
                val data = results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                val text = data?.firstOrNull()?.trim().orEmpty()
                runOnUiThread {
                    if (text.isBlank()) onStatus("I did not hear anything. Tap the microphone and try again.")
                    else onResult(text)
                }
            }
            override fun onReadyForSpeech(params: Bundle?) { runOnUiThread { onStatus("Listening...") } }
            override fun onBeginningOfSpeech() { runOnUiThread { onStatus("Listening...") } }
            override fun onRmsChanged(rmsdB: Float) {}
            override fun onBufferReceived(buffer: ByteArray?) {}
            override fun onEndOfSpeech() { runOnUiThread { onStatus("Processing your request...") } }
            override fun onError(error: Int) {
                Log.e("STT", "Error: $error")
                val message = when (error) {
                    SpeechRecognizer.ERROR_AUDIO -> "Microphone could not be opened. Check microphone permission."
                    SpeechRecognizer.ERROR_CLIENT -> "Voice input was interrupted. Try tapping the microphone again."
                    SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS -> "Microphone permission is required for voice commands."
                    SpeechRecognizer.ERROR_NETWORK,
                    SpeechRecognizer.ERROR_NETWORK_TIMEOUT -> "Speech recognition needs an internet connection."
                    SpeechRecognizer.ERROR_NO_MATCH -> "I did not understand. Please speak again."
                    SpeechRecognizer.ERROR_RECOGNIZER_BUSY -> "Voice input is busy. Try again in a moment."
                    SpeechRecognizer.ERROR_SERVER -> "The speech-recognition service is unavailable."
                    SpeechRecognizer.ERROR_SPEECH_TIMEOUT -> "I did not hear speech. Tap the microphone and try again."
                    else -> "Voice input failed. Please try again."
                }
                runOnUiThread { onStatus(message) }
            }
            override fun onPartialResults(partialResults: Bundle?) {}
            override fun onEvent(eventType: Int, params: Bundle?) {}
        })
        speechRecognizer?.startListening(intent)
    }

    override fun onDestroy() {
        super.onDestroy()
        speechRecognizer?.destroy()
        tts?.shutdown()
    }
}

// --- Networking ---
fun getAIResponse(
    context: Context,
    text: String,
    history: List<ChatMessage> = emptyList(),
    onResult: (String) -> Unit
) {
    val client = OkHttpClient()
    val historyJson = JSONArray()
    history.takeLast(12).forEach { message ->
        historyJson.put(
            JSONObject()
                .put("role", if (message.isUser) "user" else "assistant")
                .put("content", message.text)
        )
    }
    val json = JSONObject().apply {
        put("message", text)
        put("history", historyJson)
    }
    val body = json.toString().toRequestBody("application/json".toMediaTypeOrNull())

    val request = Request.Builder()
        .url("$VOICEMATE_SERVER_BASE_URL/chat")
        .post(body)
        .build()

    client.newCall(request).enqueue(object : Callback {
        override fun onFailure(call: Call, e: IOException) {
            Log.e("API_ERROR", "Could not reach AI server", e)
            (context as? ComponentActivity)?.runOnUiThread {
                onResult("Could not reach AI server at $VOICEMATE_SERVER_BASE_URL")
            }
        }
        override fun onResponse(call: Call, response: Response) {
            val resBody = response.body?.string()

            Log.d("API_RESPONSE", resBody.toString()) // DEBUG

            val reply = try {
                val json = JSONObject(resBody ?: "{}")
                if (response.isSuccessful) {
                    json.optString("reply", "Invalid response")
                } else {
                    json.optString("reply", json.optString("speech", "Server returned HTTP ${response.code}"))
                }
            } catch (e: Exception) {
                "Server response could not be read"
            }

            (context as? ComponentActivity)?.runOnUiThread {
                onResult(reply)
            }
        }
    })
}

fun enrollKnownFace(
    context: Context,
    bitmap: Bitmap,
    friendId: String,
    onResult: (String) -> Unit
) {
    val json = JSONObject().apply {
        put("person_id", friendId)
        put("image_base64", bitmap.toBase64Jpeg())
    }
    postJson(context, "$VOICEMATE_SERVER_BASE_URL/faces/enroll", json) { payload ->
        onResult(payload.optString("message", "Face enrollment completed"))
    }
}

fun recognizeKnownFace(
    context: Context,
    bitmap: Bitmap,
    onResult: (FaceApiResult) -> Unit
) {
    val json = JSONObject().apply {
        put("image_base64", bitmap.toBase64Jpeg())
    }
    postJson(context, "$VOICEMATE_SERVER_BASE_URL/faces/recognize", json) { payload ->
        onResult(
            FaceApiResult(
                speech = payload.optString("speech", "Unknown person."),
                recognized = payload.optBoolean("recognized", false),
                friendId = payload.optString("person_id", payload.optString("id", ""))
            )
        )
    }
}

fun deleteKnownFace(
    context: Context,
    friendId: String,
    onResult: (JSONObject) -> Unit
) {
    val json = JSONObject().apply { put("person_id", friendId) }
    postJson(context, "$VOICEMATE_SERVER_BASE_URL/faces/delete", json, onResult)
}

fun describeScene(
    context: Context,
    bitmap: Bitmap,
    question: String = "",
    onResult: (String) -> Unit
) {
    val json = JSONObject().apply {
        put("image_base64", bitmap.toBase64Jpeg())
        put("question", question)
    }
    postJson(context, "$VOICEMATE_SERVER_BASE_URL/scene/describe", json) { payload ->
        onResult(payload.optString("speech", "Scene description failed"))
    }
}

fun getCurrentWeather(context: Context, onResult: (String) -> Unit) {
    val fineGranted = ContextCompat.checkSelfPermission(context, Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED
    val coarseGranted = ContextCompat.checkSelfPermission(context, Manifest.permission.ACCESS_COARSE_LOCATION) == PackageManager.PERMISSION_GRANTED
    if (!fineGranted && !coarseGranted) {
        onResult("Location permission is required for live weather.")
        return
    }

    val locationManager = context.getSystemService(Context.LOCATION_SERVICE) as LocationManager
    val location = try {
        listOf(LocationManager.GPS_PROVIDER, LocationManager.NETWORK_PROVIDER)
            .filter { provider -> runCatching { locationManager.isProviderEnabled(provider) }.getOrDefault(false) }
            .mapNotNull { provider -> runCatching { locationManager.getLastKnownLocation(provider) }.getOrNull() }
            .maxByOrNull { it.time }
    } catch (e: SecurityException) {
        null
    }

    if (location == null) {
        onResult("Turn on location services, then ask for the weather again.")
        return
    }

    val json = JSONObject().apply {
        put("latitude", location.latitude)
        put("longitude", location.longitude)
    }
    postJson(context, "$VOICEMATE_SERVER_BASE_URL/weather", json) { payload ->
        onResult(payload.optString("speech", "Live weather is unavailable right now."))
    }
}

fun getCurrentLocationDescription(context: Context, onResult: (String) -> Unit) {
    val fineGranted = ContextCompat.checkSelfPermission(context, Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED
    val coarseGranted = ContextCompat.checkSelfPermission(context, Manifest.permission.ACCESS_COARSE_LOCATION) == PackageManager.PERMISSION_GRANTED
    if (!fineGranted && !coarseGranted) {
        onResult("Location permission is required to tell you where you are.")
        return
    }

    Thread {
        val locationManager = context.getSystemService(Context.LOCATION_SERVICE) as LocationManager
        val location = try {
            listOf(LocationManager.GPS_PROVIDER, LocationManager.NETWORK_PROVIDER)
                .filter { provider -> runCatching { locationManager.isProviderEnabled(provider) }.getOrDefault(false) }
                .mapNotNull { provider -> runCatching { locationManager.getLastKnownLocation(provider) }.getOrNull() }
                .maxByOrNull { it.time }
        } catch (e: SecurityException) {
            null
        }

        val result = if (location == null) {
            "Turn on location services, then ask where you are again."
        } else if (!Geocoder.isPresent()) {
            "Your coordinates are ${location.latitude}, ${location.longitude}, but an address is unavailable."
        } else {
            try {
                val addresses: List<Address> = Geocoder(context, Locale.getDefault())
                    .getFromLocation(location.latitude, location.longitude, 1)
                    .orEmpty()
                val address = addresses.firstOrNull()
                if (address == null) {
                    "I found your coordinates, but I could not identify the nearby place."
                } else {
                    val parts = listOfNotNull(
                        address.featureName,
                        address.premises,
                        address.thoroughfare,
                        address.subLocality,
                        address.locality,
                        address.subAdminArea,
                        address.adminArea,
                        address.countryName
                    ).map { it.trim() }
                        .filter { it.isNotBlank() }
                        .distinct()
                    if (parts.isEmpty()) {
                        "I found your coordinates, but no nearby address name was available."
                    } else {
                        "You are near ${parts.joinToString(", ")}."
                    }
                }
            } catch (e: Exception) {
                "I found your location, but the nearby address could not be loaded."
            }
        }

        (context as? ComponentActivity)?.runOnUiThread { onResult(result) }
    }.start()
}

fun assessCrosswalk(
    context: Context,
    bitmap: Bitmap,
    onResult: (String) -> Unit,
    onRoadContext: (Boolean) -> Unit = {}
) {
    val json = JSONObject().apply {
        put("image_base64", bitmap.toBase64Jpeg())
    }
    postJson(context, "$VOICEMATE_SERVER_BASE_URL/crosswalk/assess", json) { payload ->
        onRoadContext(payload.optBoolean("road_context", false))
        onResult(payload.optString("speech", "Crosswalk assessment failed"))
    }
}

fun resolveVoiceIntent(
    context: Context,
    text: String,
    onResult: (VoiceActionResult) -> Unit
) {
    val json = JSONObject().apply {
        put("text", text)
    }
    postJson(context, "$VOICEMATE_SERVER_BASE_URL/intent/resolve", json) { payload ->
        onResult(
            VoiceActionResult(
                speech = payload.optString("speech", "Command not understood"),
                intent = payload.optString("intent", ""),
                target = payload.optString("target", "")
            )
        )
    }
}

private fun postJson(
    context: Context,
    url: String,
    json: JSONObject,
    onResult: (JSONObject) -> Unit
) {
    val body = json.toString().toRequestBody("application/json".toMediaTypeOrNull())
    val request = Request.Builder().url(url).post(body).build()
    OkHttpClient().newCall(request).enqueue(object : Callback {
        override fun onFailure(call: Call, e: IOException) {
            Log.e("API_ERROR", "Could not reach $url", e)
            val fallback = JSONObject()
                .put("message", "Could not reach VoiceMate server")
                .put("speech", "Could not reach VoiceMate server at $VOICEMATE_SERVER_BASE_URL")
            (context as? ComponentActivity)?.runOnUiThread { onResult(fallback) }
        }

        override fun onResponse(call: Call, response: Response) {
            val bodyText = response.body?.string().orEmpty()
            val payload = try {
                JSONObject(bodyText)
            } catch (e: Exception) {
                JSONObject()
                    .put("message", "Server response could not be read")
                    .put("speech", "Server response could not be read")
            }
            if (!response.isSuccessful) {
                payload.put("message", payload.optString("message", "Server returned HTTP ${response.code}"))
                payload.put("speech", payload.optString("speech", "Server returned HTTP ${response.code}"))
            }
            (context as? ComponentActivity)?.runOnUiThread { onResult(payload) }
        }
    })
}

private fun Bitmap.toBase64Jpeg(): String {
    val stream = ByteArrayOutputStream()
    compress(Bitmap.CompressFormat.JPEG, 82, stream)
    return Base64.encodeToString(stream.toByteArray(), Base64.NO_WRAP)
}

fun executeMobileIntent(context: Context, action: VoiceActionResult): String {
    val intent = action.intent.uppercase(Locale.getDefault())
    val target = action.target.uppercase(Locale.getDefault())

    if (intent == "SEARCH") {
        val query = action.target.ifBlank { "nearby help" }
        val webIntent = Intent(Intent.ACTION_VIEW, Uri.parse("https://www.google.com/search?q=${Uri.encode(query)}"))
        context.startActivity(webIntent)
        return "Searching for $query"
    }

    if (intent == "OPEN") {
        return openUsefulMobileApp(context, target)
    }

    if (intent == "PLAY" && target.contains("MUSIC")) {
        return openUsefulMobileApp(context, "MUSIC")
    }

    if (intent == "STOP" && target.contains("MUSIC")) {
        val audioManager = context.getSystemService(Context.AUDIO_SERVICE) as AudioManager
        audioManager.dispatchMediaKeyEvent(KeyEvent(KeyEvent.ACTION_DOWN, KeyEvent.KEYCODE_MEDIA_PAUSE))
        audioManager.dispatchMediaKeyEvent(KeyEvent(KeyEvent.ACTION_UP, KeyEvent.KEYCODE_MEDIA_PAUSE))
        return "Music paused."
    }

    if (intent == "MINIMIZE_WINDOW" || intent == "SYSTEM_MINIMIZE") {
        return "Window controls are not available on Android."
    }

    if (intent == "MAXIMIZE_WINDOW" || intent == "SYSTEM_MAXIMIZE") {
        return "The app is already using the phone screen."
    }

    return "I understood ${action.speech}, but this command is not supported on mobile yet."
}

private fun String.directAppTarget(): String? {
    val text = lowercase(Locale.getDefault())
    val standaloneApp = text.trim() in setOf(
        "whatsapp", "whats app", "instagram", "chrome", "browser", "youtube",
        "contacts", "contact", "phone", "dialer", "settings", "maps", "camera",
        "messages", "sms", "gmail", "email", "clock", "alarm"
    )
    if (!(text.contains("open") || text.contains("launch") || text.contains("start") || standaloneApp)) return null
    return when {
        "whatsapp" in text || "whats app" in text -> "WHATSAPP"
        "instagram" in text -> "INSTAGRAM"
        "chrome" in text || "browser" in text -> "CHROME"
        "youtube" in text -> "YOUTUBE"
        "contact" in text || "phonebook" in text -> "CONTACTS"
        "phone" in text || "dialer" in text || "call app" in text -> "PHONE"
        "setting" in text -> "SETTINGS"
        "map" in text || "navigation" in text -> "MAPS"
        "camera" in text -> "CAMERA"
        "message" in text || "sms" in text -> "MESSAGES"
        "gmail" in text || "email" in text -> "GMAIL"
        "clock" in text || "alarm" in text -> "CLOCK"
        else -> null
    }
}

fun executeCallCommand(context: Context, spokenText: String, friends: List<FriendContact>): String {
    val target = spokenText.normalizeForContactMatch()
        .replace("please", "")
        .replace("call", "")
        .replace("phone", "")
        .replace("dial", "")
        .trim()

    val directNumber = Regex("""\+?\d[\d\s-]{5,}\d""")
        .find(spokenText)
        ?.value
        ?.filter { it.isDigit() || it == '+' }

    val friend = friends.firstOrNull {
        it.matchesCallTarget(target)
    }

    val number = directNumber ?: friend?.contactNumber.orEmpty().filter { it.isDigit() || it == '+' }
    if (number.isBlank()) {
        return if (friends.isEmpty()) {
            "No saved friends found. Add friends with phone numbers in the friends menu."
        } else {
            "I could not find that contact in friends."
        }
    }

    val label = friend?.name ?: number
    val uri = Uri.parse("tel:$number")
    val canCall = ContextCompat.checkSelfPermission(context, Manifest.permission.CALL_PHONE) == PackageManager.PERMISSION_GRANTED
    val canDirectCall = canCall || isDefaultPhoneApp(context)
    if (!canDirectCall) {
        requestDefaultPhoneApp(context)
        return "Please approve VoiceMate as the default phone app, then say call $label again."
    }

    return try {
        context.startActivity(Intent(Intent.ACTION_CALL, uri))
        "Calling $label."
    } catch (e: SecurityException) {
        context.startActivity(Intent(Intent.ACTION_DIAL, uri))
        "Opening dialer for $label."
    }
}

private fun FriendContact.matchesCallTarget(target: String): Boolean {
    if (target.isBlank()) return false
    val friendName = name.normalizeForContactMatch()
    val relationName = relation.normalizeForContactMatch()
    val nameParts = friendName.split(" ").filter { it.isNotBlank() }
    return (friendName.isNotBlank() && (friendName in target || target in friendName)) ||
        (relationName.isNotBlank() && (relationName in target || target in relationName)) ||
        nameParts.any { part -> part.length >= 2 && part in target }
}

private fun String.normalizeForContactMatch(): String =
    lowercase(Locale.getDefault())
        .replace(Regex("[^a-z0-9+ ]"), " ")
        .replace(Regex("\\s+"), " ")
        .trim()

fun isDefaultPhoneApp(context: Context): Boolean {
    val telecomManager = context.getSystemService(Context.TELECOM_SERVICE) as? TelecomManager
    return telecomManager?.defaultDialerPackage == context.packageName
}

fun requestDefaultPhoneApp(context: Context): String {
    if (isDefaultPhoneApp(context)) {
        return "VoiceMate is already the default phone app."
    }

    return try {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val roleManager = context.getSystemService(RoleManager::class.java)
            if (roleManager != null && roleManager.isRoleAvailable(RoleManager.ROLE_DIALER)) {
                if (!roleManager.isRoleHeld(RoleManager.ROLE_DIALER)) {
                    context.startActivity(roleManager.createRequestRoleIntent(RoleManager.ROLE_DIALER))
                    "Approve VoiceMate as the default phone app."
                } else {
                    "VoiceMate is already the default phone app."
                }
            } else {
                "This phone does not allow changing the default phone app here."
            }
        } else {
            val intent = Intent(TelecomManager.ACTION_CHANGE_DEFAULT_DIALER).apply {
                putExtra(TelecomManager.EXTRA_CHANGE_DEFAULT_DIALER_PACKAGE_NAME, context.packageName)
            }
            context.startActivity(intent)
            "Approve VoiceMate as the default phone app."
        }
    } catch (e: Exception) {
        Log.e("DefaultDialer", "Could not request default dialer role", e)
        "Could not open the default phone app setting on this device."
    }
}

private fun openUsefulMobileApp(context: Context, target: String): String {
    val packages = when {
        "WHATSAPP" in target -> listOf("com.whatsapp", "com.whatsapp.w4b", "com.whatsapp.beta")
        "CHROME" in target -> listOf("com.android.chrome", "com.google.android.apps.chrome")
        "INSTAGRAM" in target -> listOf("com.instagram.android")
        "YOUTUBE" in target -> listOf("com.google.android.youtube")
        "MAP" in target || "NAVIGATION" in target -> listOf("com.google.android.apps.maps")
        "PHONE" in target || "CALL" in target -> emptyList()
        "MESSAGE" in target || "SMS" in target -> listOf("com.google.android.apps.messaging", "com.samsung.android.messaging")
        "CONTACT" in target || "PHONEBOOK" in target -> listOf("com.android.contacts", "com.google.android.contacts")
        "GMAIL" in target || "MAIL" in target -> listOf("com.google.android.gm")
        "SETTINGS" in target -> emptyList()
        "CAMERA" in target -> listOf("com.google.android.GoogleCamera", "com.sec.android.app.camera")
        "CLOCK" in target || "ALARM" in target -> listOf("com.google.android.deskclock", "com.sec.android.app.clockpackage")
        "MUSIC" in target -> listOf("com.spotify.music", "com.google.android.apps.youtube.music", "com.amazon.mp3")
        "LOOKOUT" in target -> listOf("com.google.android.apps.accessibility.reveal")
        "BE" in target && "EYES" in target -> listOf("com.bemyeyes.bemyeyes")
        "PAYTM" in target -> listOf("net.one97.paytm")
        "GPAY" in target || "GOOGLEPAY" in target || "GOOGLE_PAY" in target -> listOf("com.google.android.apps.nbu.paisa.user")
        "PHONEPE" in target -> listOf("com.phonepe.app")
        else -> emptyList()
    }

    if ("PHONE" in target || "CALL" in target) {
        context.startActivity(Intent(Intent.ACTION_DIAL))
        return "Opening phone"
    }

    if ("SETTINGS" in target) {
        context.startActivity(Intent(android.provider.Settings.ACTION_SETTINGS))
        return "Opening settings"
    }

    for (packageName in packages) {
        val launchIntent = context.packageManager.getLaunchIntentForPackage(packageName)
        if (launchIntent != null) {
            context.startActivity(launchIntent)
            return "Opening ${target.lowercase(Locale.getDefault()).replace('_', ' ')}"
        }
    }

    val launcherIntent = Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER)
    val matchingApp = context.packageManager.queryIntentActivities(launcherIntent, 0)
        .firstOrNull { info ->
            val label = info.loadLabel(context.packageManager).toString().uppercase(Locale.getDefault())
            target.split('_', ' ').any { part -> part.length > 2 && label.contains(part) }
        }
    if (matchingApp != null) {
        context.startActivity(context.packageManager.getLaunchIntentForPackage(matchingApp.activityInfo.packageName))
        return "Opening ${target.lowercase(Locale.getDefault()).replace('_', ' ')}"
    }

    return "${target.lowercase(Locale.getDefault()).replace('_', ' ')} is not installed on this phone"
}

fun isMobileAppInstalled(context: Context, target: String): Boolean {
    val knownPackages = when {
        "WHATSAPP" in target -> listOf("com.whatsapp", "com.whatsapp.w4b", "com.whatsapp.beta")
        "CHROME" in target -> listOf("com.android.chrome", "com.google.android.apps.chrome")
        "INSTAGRAM" in target -> listOf("com.instagram.android")
        "YOUTUBE" in target -> listOf("com.google.android.youtube")
        "MAP" in target || "NAVIGATION" in target -> listOf("com.google.android.apps.maps")
        "GMAIL" in target || "MAIL" in target -> listOf("com.google.android.gm")
        "CONTACT" in target || "PHONEBOOK" in target -> listOf("com.android.contacts", "com.google.android.contacts")
        else -> emptyList()
    }
    if (knownPackages.any { context.packageManager.getLaunchIntentForPackage(it) != null }) return true

    val launcherIntent = Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER)
    return context.packageManager.queryIntentActivities(launcherIntent, 0).any { info ->
        val label = info.loadLabel(context.packageManager).toString().uppercase(Locale.getDefault())
        target.split('_', ' ').any { part -> part.length > 2 && label.contains(part) }
    }
}

fun adjustMediaVolume(context: Context, direction: Int): String {
    val audioManager = context.getSystemService(Context.AUDIO_SERVICE) as AudioManager
    audioManager.adjustStreamVolume(AudioManager.STREAM_MUSIC, direction, AudioManager.FLAG_SHOW_UI)
    return when (direction) {
        AudioManager.ADJUST_RAISE -> "Volume increased."
        AudioManager.ADJUST_LOWER -> "Volume decreased."
        else -> "Volume muted."
    }
}

fun currentDateTimeAnswer(question: String): String {
    val now = Date()
    val locale = Locale.getDefault()
    val day = SimpleDateFormat("EEEE", locale).format(now)
    val date = SimpleDateFormat("d MMMM yyyy", locale).format(now)
    val time = SimpleDateFormat("h:mm a", locale).format(now)
    val month = SimpleDateFormat("MMMM", locale).format(now)
    val lower = question.lowercase(locale)

    return when {
        lower.contains("date and time") || lower.contains("date & time") -> "Today is $day, $date. The current time is $time."
        lower.contains("month") -> "The current month is $month. Today is $date."
        lower.contains("time") -> "The current time is $time."
        lower.contains("year") -> "This year is ${SimpleDateFormat("yyyy", locale).format(now)}. Today is $day, $date."
        lower.contains("day") && !lower.contains("date") -> "Today is $day, $date."
        lower.contains("date") || lower.contains("today") -> "Today is $day, $date."
        else -> "Today is $day, $date. The current time is $time."
    }
}

private fun String.isDateTimeRequest(): Boolean =
    contains("what day") ||
        contains("which day") ||
        contains("today's date") ||
        contains("todays date") ||
        contains("what is the date") ||
        contains("what's the date") ||
        contains("current date") ||
        contains("what year") ||
        contains("which year") ||
        contains("what time") ||
        contains("current time") ||
        contains("what month") ||
        contains("which month") ||
        contains("current month") ||
        contains("what is the month") ||
        contains("date and time") ||
        contains("today")

private fun String.looksLikeMobileIntent(): Boolean {
    val text = lowercase(Locale.getDefault())
    return text.startsWith("open ") ||
        text.startsWith("search ") ||
        text.startsWith("google ") ||
        text.startsWith("call ") ||
        text.startsWith("message ") ||
        text.startsWith("navigate ") ||
        text.startsWith("play ") ||
        text.startsWith("stop ") ||
        text.contains("open whatsapp") ||
        text.contains("open maps")
}

private fun String.isFaceRecognitionRequest(): Boolean =
    contains("who is this") ||
        contains("who's this") ||
        contains("who is in front") ||
        contains("recognize face") ||
        contains("identify face") ||
        contains("identify person")

private fun String.isFriendRegistrationRequest(): Boolean =
    contains("add friend") ||
        contains("save friend") ||
        contains("register friend") ||
        contains("add face") ||
        contains("save face") ||
        contains("known face")

private fun String.isSceneDescriptionRequest(): Boolean =
    contains("describe") ||
        contains("what is this") ||
        contains("what's this") ||
        contains("what is in front") ||
        contains("what's in front") ||
        contains("front of me") ||
        contains("what do you see") ||
        contains("scene") ||
        contains("is there") ||
        contains("are there") ||
        contains("any ") ||
        contains("water") ||
        contains("bottle") ||
        contains("to my right") ||
        contains("on my right") ||
        contains("to my left") ||
        contains("on my left")

private fun String.isWeatherRequest(): Boolean =
    contains("weather") ||
        contains("forecast") ||
        contains("temperature") ||
        contains("is it raining") ||
        contains("will it rain") ||
        contains("rain today")

private fun String.isCrosswalkScanResultRequest(): Boolean =
    contains("scan complete") ||
        contains("finished scanning") ||
        contains("done scanning") ||
        contains("left is clear") ||
        contains("right is clear") ||
        contains("both sides are clear") ||
        contains("finished the scan")

private fun String.isLocationRequest(): Boolean =
    contains("where am i") ||
        contains("where are we") ||
        contains("my current location") ||
        contains("current location") ||
        contains("tell me my location") ||
        contains("nearby location") ||
        contains("what place am i in")

private fun String.isCrossingRequest(): Boolean =
    contains("help me cross") ||
        contains("i want to cross") ||
        contains("cross the road") ||
        contains("cross road") ||
        contains("opposite of the road") ||
        contains("reach opposite") ||
        contains("can i cross") ||
        contains("crosswalk") ||
        contains("cross walk") ||
        contains("crossword") ||
        contains("cross word") ||
        contains("crossing assistance") ||
        contains("crossing help") ||
        contains("road crossing") ||
        contains("traffic signal")

@Composable
fun rememberUserIsMoving(context: Context): Boolean {
    var isMoving by remember { mutableStateOf(false) }
    var lastMovementAt by remember { mutableLongStateOf(0L) }

    LaunchedEffect(lastMovementAt) {
        if (lastMovementAt == 0L) return@LaunchedEffect
        delay(1500)
        if (System.currentTimeMillis() - lastMovementAt >= 1400) {
            isMoving = false
        }
    }

    DisposableEffect(context) {
        val sensorManager = context.getSystemService(Context.SENSOR_SERVICE) as? SensorManager
        val accelerometer = sensorManager?.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
        val listener = object : SensorEventListener {
            override fun onSensorChanged(event: SensorEvent) {
                val x = event.values[0]
                val y = event.values[1]
                val z = event.values[2]
                val magnitude = kotlin.math.sqrt(x * x + y * y + z * z)
                val motion = kotlin.math.abs(magnitude - SensorManager.GRAVITY_EARTH)
                if (motion > 1.1f) {
                    isMoving = true
                    lastMovementAt = System.currentTimeMillis()
                }
            }

            override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
        }

        if (accelerometer != null) {
            sensorManager?.registerListener(listener, accelerometer, SensorManager.SENSOR_DELAY_NORMAL)
        }

        onDispose {
            sensorManager?.unregisterListener(listener)
        }
    }

    return isMoving
}

// --- Main App Logic ---
@Composable
fun VoiceMateApp(onStartListening: ((String) -> Unit, (String) -> Unit) -> Unit, speak: (String) -> Unit) {
    val context = LocalContext.current
    val permissions = arrayOf(
        Manifest.permission.CAMERA,
        Manifest.permission.RECORD_AUDIO,
        Manifest.permission.CALL_PHONE,
        Manifest.permission.ACCESS_COARSE_LOCATION,
        Manifest.permission.ACCESS_FINE_LOCATION
    )
    val savedData = remember { getSavedProfile(context) }

    var userProfile by remember { mutableStateOf(savedData.first) }
    var isRegistered by remember { mutableStateOf(savedData.second) }
    var hasPermissions by remember {
        mutableStateOf(permissions.all { ContextCompat.checkSelfPermission(context, it) == PackageManager.PERMISSION_GRANTED })
    }

    val launcher = rememberLauncherForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { map ->
        hasPermissions = map.values.all { it }
    }

    if (!hasPermissions) {
        PermissionRequestScreen { launcher.launch(permissions) }
    } else if (!isRegistered) {
        RegistrationScreen { name, dob, mobile, address ->
            val newProfile = userProfile.copy(name = name, dob = dob, mobile = mobile, address = address)
            userProfile = newProfile
            isRegistered = true
            saveProfile(context, newProfile, true)
        }
    } else {
        MainAppContent(userProfile, onStartListening, speak) { updated ->
            userProfile = updated
            saveProfile(context, updated, true)
        }
    }
}

@Composable
fun MainAppContent(
    profile: UserProfile,
    onStartListening: ((String) -> Unit, (String) -> Unit) -> Unit,
    speak: (String) -> Unit,
    onProfileUpdate: (UserProfile) -> Unit
) {
    val context = LocalContext.current
    val isUserMoving = rememberUserIsMoving(context)
    var currentDestination by remember { mutableStateOf(AppDestinations.HOME) }
    var isEditing by remember { mutableStateOf(false) }
    var homePreviewView by remember { mutableStateOf<PreviewView?>(null) }
    var isSceneBusy by remember { mutableStateOf(false) }
    var isCrosswalkBusy by remember { mutableStateOf(false) }
    var crosswalkGuidanceActive by remember { mutableStateOf(false) }
    var isAutoRoadCheckBusy by remember { mutableStateOf(false) }
    var lastAppTarget by remember { mutableStateOf("") }
    var roadContextDetected by remember { mutableStateOf(false) }
    var lastCrosswalkSpeech by remember { mutableStateOf("") }
    var lastCrosswalkSpeechAt by remember { mutableStateOf(0L) }
    var friends by remember { mutableStateOf<List<FriendContact>>(emptyList()) }
    val chatMessages = remember { mutableStateListOf<ChatMessage>() }

    LaunchedEffect(Unit) {
        friends = loadKnownFriends(context)
    }

    LaunchedEffect(crosswalkGuidanceActive, homePreviewView, isUserMoving) {
        while (crosswalkGuidanceActive) {
            if (!isUserMoving && !roadContextDetected) {
                crosswalkGuidanceActive = false
                break
            }
            val frame = homePreviewView?.bitmap
            if (frame != null && !isCrosswalkBusy) {
                isCrosswalkBusy = true
                assessCrosswalk(context, frame, { assessment ->
                    isCrosswalkBusy = false
                    val now = System.currentTimeMillis()
                    val shouldSpeak = assessment.isNotBlank() && crosswalkGuidanceActive &&
                        (assessment != lastCrosswalkSpeech || now - lastCrosswalkSpeechAt > 10000L)
                    if (shouldSpeak) {
                        lastCrosswalkSpeech = assessment
                        lastCrosswalkSpeechAt = now
                        chatMessages.add(ChatMessage(assessment, false))
                        speak(assessment)
                    }
                }, { roadVisible ->
                    if (!roadVisible && crosswalkGuidanceActive) {
                        crosswalkGuidanceActive = false
                        roadContextDetected = false
                    }
                })
            }
            delay(3500)
        }
    }

    fun hasRoadContext(sceneDescription: String): Boolean {
        val text = sceneDescription.lowercase(Locale.getDefault())
        val normalized = text.uppercase(Locale.getDefault())
        if (normalized.contains("NO_ROAD") ||
            text.contains("no road") ||
            text.contains("not a road") ||
            text.contains("indoor") ||
            text.contains("room") ||
            text.contains("wall") ||
            text.contains("table") ||
            text.contains("gate")
        ) return false
        val roadSignals = listOf(
            "road", "street", "path", "pathway", "route", "sidewalk", "pavement",
            "traffic", "crosswalk", "pedestrian crossing", "zebra crossing",
            "lane", "intersection", "traffic signal", "vehicle",
            "vehicles", "car", "cars", "bus", "truck", "motorcycle", "scooter"
        )
        return roadSignals.any { it in text }
    }

    fun isConfirmedRoadScene(result: String): Boolean {
        val normalized = result.trim().uppercase(Locale.getDefault())
        return normalized.contains("ROAD_PRESENT") && !normalized.contains("NO_ROAD")
    }

    // Keep the safety feature proactive: inspect the live camera periodically and
    // announce only actionable safety conditions in the current camera view.
    LaunchedEffect(homePreviewView, currentDestination, crosswalkGuidanceActive) {
        var roadConfirmations = 0
        var lastSafetyAnnouncement = ""
        while (homePreviewView != null && currentDestination == AppDestinations.HOME) {
            delay(5000)
            val frame = homePreviewView?.bitmap
            if (frame == null || isSceneBusy || isCrosswalkBusy || isAutoRoadCheckBusy) continue

            isAutoRoadCheckBusy = true
            describeScene(
                context,
                frame,
                "Inspect the camera for a blind pedestrian. Reply with one line using only these tokens: ROAD_PRESENT or NO_ROAD; OBSTACLE_PRESENT or NO_OBSTACLE; OBSTACLE_NEAR or NO_NEAR_OBSTACLE; GATE_NEAR or NO_NEAR_GATE; OBSTACLE_LEFT, OBSTACLE_RIGHT, OBSTACLE_CENTER, or OBSTACLE_UNKNOWN; STEP_UP, STEP_DOWN, or NO_STEP; CURVE_LEFT, CURVE_RIGHT, or NO_CURVE; SHARP_OBJECT or NO_SHARP_OBJECT. Use ROAD_PRESENT only for an outdoor road or walkable path, never for a room, floor, table, doorway, or indoor hallway. Use OBSTACLE_NEAR or GATE_NEAR only when a door, gate, table, chair, wall, or other object is close enough to collide with, about half a meter or less. Use STEP_UP or STEP_DOWN only for clearly visible steps or curbs."
            ) { description ->
                isAutoRoadCheckBusy = false
                val normalized = description.trim().uppercase(Locale.getDefault())
                val roadVisible = normalized.contains("ROAD_PRESENT") && !normalized.contains("NO_ROAD")
                val nearGate = normalized.contains("GATE_NEAR") && !normalized.contains("NO_NEAR_GATE")
                val nearObstacle = normalized.contains("OBSTACLE_NEAR") && !normalized.contains("NO_NEAR_OBSTACLE")
                val stepUp = normalized.contains("STEP_UP")
                val stepDown = normalized.contains("STEP_DOWN")
                val curveLeft = normalized.contains("CURVE_LEFT")
                val curveRight = normalized.contains("CURVE_RIGHT")
                val sharpObject = normalized.contains("SHARP_OBJECT") && !normalized.contains("NO_SHARP_OBJECT")
                roadConfirmations = if (roadVisible) roadConfirmations + 1 else 0
                val direction = when {
                    normalized.contains("OBSTACLE_LEFT") -> "slightly to your left"
                    normalized.contains("OBSTACLE_RIGHT") -> "slightly to your right"
                    else -> "directly ahead"
                }
                val safetyAnnouncement = when {
                    nearGate -> "Warning. A gate is very close $direction. Stop to avoid hitting it."
                    nearObstacle -> "Warning. There is a nearby obstacle $direction. Stop and move around it carefully."
                    sharpObject -> "Warning. A sharp or pointed object may hurt you ahead. Stop and move around it."
                    stepUp -> "Warning. Steps go upward ahead. Slow down and lift the phone to see the next step."
                    stepDown -> "Warning. Steps go downward ahead. Slow down and keep the phone pointed at the ground."
                    curveLeft -> "The path curves left ahead. Slow down and follow the path carefully."
                    curveRight -> "The path curves right ahead. Slow down and follow the path carefully."
                    else -> ""
                }
                if (safetyAnnouncement.isNotBlank() && safetyAnnouncement != lastSafetyAnnouncement) {
                    lastSafetyAnnouncement = safetyAnnouncement
                    chatMessages.add(ChatMessage(safetyAnnouncement, false))
                    speak(safetyAnnouncement)
                } else if (safetyAnnouncement.isBlank()) {
                    lastSafetyAnnouncement = ""
                }
                if (roadConfirmations >= 2 && !crosswalkGuidanceActive) {
                    roadContextDetected = true
                    crosswalkGuidanceActive = true
                    val reply = "Road or path detected. Stop at the edge, raise the phone slightly, then scan left and right before crossing."
                    chatMessages.add(ChatMessage(reply, false))
                    speak(reply)
                }
            }
        }
    }

    fun describeCurrentScene(question: String = "") {
        if (isSceneBusy || isCrosswalkBusy) return
        val frame = homePreviewView?.bitmap
        if (frame == null) {
            val reply = "Camera frame is not ready."
            chatMessages.add(ChatMessage(reply, false))
            speak(reply)
            return
        }

        isSceneBusy = true
        val reply = "Describing the scene."
        chatMessages.add(ChatMessage(reply, false))
        speak(reply)
        describeScene(context, frame, question) { description ->
            isSceneBusy = false
            chatMessages.add(ChatMessage(description, false))
            speak(description)
            roadContextDetected = hasRoadContext(description)
            if (roadContextDetected || isUserMoving) {
                crosswalkGuidanceActive = true
                val guidanceIntro = if (roadContextDetected) {
                    "Road or vehicles detected. Starting crossing guidance."
                } else {
                    "Movement detected. Starting crossing guidance."
                }
                chatMessages.add(ChatMessage(guidanceIntro, false))
                speak(guidanceIntro)
            }
        }
    }

    fun startCrosswalkGuidance() {
        if (crosswalkGuidanceActive) {
            val reply = "Road crossing guidance is already active."
            chatMessages.add(ChatMessage(reply, false))
            speak(reply)
            return
        }
        val frame = homePreviewView?.bitmap
        if (frame == null) {
            val reply = "Camera frame is not ready."
            chatMessages.add(ChatMessage(reply, false))
            speak(reply)
            return
        }

        if (!isUserMoving && !roadContextDetected) {
            isSceneBusy = true
            val checking = "Checking whether this is a road scene."
            chatMessages.add(ChatMessage(checking, false))
            speak(checking)
            describeScene(
                context,
                frame,
                "Reply with exactly ROAD_PRESENT if an outdoor road, street, traffic lane, or vehicle scene is clearly visible. Reply with exactly NO_ROAD for a room, wall, gate, patio, table, chair, floor, doorway, or any non-road scene."
            ) { description ->
                isSceneBusy = false
                roadContextDetected = isConfirmedRoadScene(description)
                if (!roadContextDetected) {
                    val reply = "I cannot confirm a road scene yet. Point the camera toward the road and try again."
                    chatMessages.add(ChatMessage(reply, false))
                    speak(reply)
                } else {
                    crosswalkGuidanceActive = true
                    val reply = "Road scene detected. Starting crossing guidance."
                    chatMessages.add(ChatMessage(reply, false))
                    speak(reply)
                }
            }
            return
        }

        crosswalkGuidanceActive = true
        val reply = "Stop at the road edge. Raise the phone slightly and scan left, then right. I will warn about approaching vehicles and very close obstacles."
        chatMessages.add(ChatMessage(reply, false))
        speak(reply)
    }

    fun stopCrosswalkGuidance() {
        crosswalkGuidanceActive = false
        val reply = "Road crossing guidance stopped."
        chatMessages.add(ChatMessage(reply, false))
        speak(reply)
    }

    fun scanCrosswalkNow() {
        val frame = homePreviewView?.bitmap
        if (frame == null || isCrosswalkBusy) return
        isCrosswalkBusy = true
        val checking = "Checking both sides again."
        chatMessages.add(ChatMessage(checking, false))
        speak(checking)
        var roadVisible = true
        assessCrosswalk(context, frame, { assessment ->
            isCrosswalkBusy = false
            if (roadVisible && assessment.isNotBlank()) {
                chatMessages.add(ChatMessage(assessment, false))
                speak(assessment)
            }
        }, { visible ->
            roadVisible = visible
            if (!visible) {
                crosswalkGuidanceActive = false
                roadContextDetected = false
            }
        })
    }

    fun recognizeCurrentHomeFace() {
        if (isSceneBusy || isCrosswalkBusy) return
        val frame = homePreviewView?.bitmap
        if (frame == null) {
            val reply = "Camera frame is not ready."
            chatMessages.add(ChatMessage(reply, false))
            speak(reply)
            return
        }
        isSceneBusy = true
        val reply = "Checking who is in front of you."
        chatMessages.add(ChatMessage(reply, false))
        speak(reply)
        recognizeKnownFace(context, frame) { result ->
            isSceneBusy = false
            val matchedFriend = friends.firstOrNull { it.id == result.friendId }
            val spoken = if (result.recognized && matchedFriend != null) {
                "${matchedFriend.name} recognized. Relation: ${matchedFriend.relation}."
            } else {
                result.speech
            }
            chatMessages.add(ChatMessage(spoken, false))
            speak(spoken)
        }
    }

    NavigationSuiteScaffold(
        navigationSuiteItems = {
            AppDestinations.entries.forEach {
                item(
                    icon = { Icon(it.icon, contentDescription = it.label) },
                    label = { Text(it.label) },
                    selected = it == currentDestination,
                    onClick = { currentDestination = it; isEditing = false }
                )
            }
        }
    ) {
        Scaffold { padding ->
            Box(Modifier.padding(padding)) {
                when (currentDestination) {
                    AppDestinations.HOME -> {
                        Column(Modifier.fillMaxSize()) {
                            CameraPreview(
                                modifier = Modifier.fillMaxWidth().aspectRatio(1f),
                                speak = speak,
                                onPreviewReady = { homePreviewView = it }
                            )
                            ChatSection(
                                messages = chatMessages,
                                modifier = Modifier.weight(1f),
                                onMicClick = {
                                    chatMessages.add(ChatMessage("Listening...", false))
                                    onStartListening({ text ->
                                        chatMessages.add(ChatMessage(text, true))
                                        val lowerText = text.lowercase(Locale.getDefault())
                                        val directAppTarget = lowerText.directAppTarget()
                                        if (lowerText.contains("increase volume") || lowerText.contains("raise volume") || lowerText.contains("turn up volume") || lowerText.contains("volume up") || lowerText == "up volume") {
                                            val reply = adjustMediaVolume(context, AudioManager.ADJUST_RAISE)
                                            chatMessages.add(ChatMessage(reply, false))
                                            speak(reply)
                                        } else if (lowerText.contains("decrease volume") || lowerText.contains("lower volume") || lowerText.contains("turn down volume") || lowerText.contains("volume down") || lowerText == "down volume") {
                                            val reply = adjustMediaVolume(context, AudioManager.ADJUST_LOWER)
                                            chatMessages.add(ChatMessage(reply, false))
                                            speak(reply)
                                        } else if (lowerText.contains("mute volume") || lowerText == "mute") {
                                            val reply = adjustMediaVolume(context, AudioManager.ADJUST_MUTE)
                                            chatMessages.add(ChatMessage(reply, false))
                                            speak(reply)
                                        } else if (directAppTarget != null) {
                                            lastAppTarget = directAppTarget
                                            val reply = executeMobileIntent(context, VoiceActionResult("Opening", "OPEN", directAppTarget))
                                            chatMessages.add(ChatMessage(reply, false))
                                            speak(reply)
                                        } else if ((lowerText.contains("open it") || lowerText.contains("open that") || lowerText.contains("then open")) && lastAppTarget.isNotBlank()) {
                                            val reply = executeMobileIntent(context, VoiceActionResult("Opening", "OPEN", lastAppTarget))
                                            chatMessages.add(ChatMessage(reply, false))
                                            speak(reply)
                                        } else if ((lowerText.contains("is it installed") || lowerText.contains("is installed")) && lastAppTarget.isNotBlank()) {
                                            val reply = if (isMobileAppInstalled(context, lastAppTarget)) {
                                                "${lastAppTarget.lowercase(Locale.getDefault()).replace('_', ' ')} is installed."
                                            } else {
                                                "${lastAppTarget.lowercase(Locale.getDefault()).replace('_', ' ')} is not installed."
                                            }
                                            chatMessages.add(ChatMessage(reply, false))
                                            speak(reply)
                                        } else if (lowerText.isFaceRecognitionRequest()) {
                                            recognizeCurrentHomeFace()
                                        } else if (lowerText.isFriendRegistrationRequest()) {
                                            val reply = "Opening faces. Save their name, relationship, contact number, and face picture here."
                                            currentDestination = AppDestinations.FACES
                                            chatMessages.add(ChatMessage(reply, false))
                                            speak(reply)
                                        } else if (lowerText.isLocationRequest()) {
                                            chatMessages.add(ChatMessage("Finding your nearby location...", false))
                                            getCurrentLocationDescription(context) { location ->
                                                chatMessages.add(ChatMessage(location, false))
                                                speak(location)
                                            }
                                        } else if (lowerText.isWeatherRequest()) {
                                            chatMessages.add(ChatMessage("Checking the current weather...", false))
                                            getCurrentWeather(context) { weather ->
                                                chatMessages.add(ChatMessage(weather, false))
                                                speak(weather)
                                            }
                                        } else if (lowerText.isDateTimeRequest()) {
                                            val reply = currentDateTimeAnswer(text)
                                            chatMessages.add(ChatMessage(reply, false))
                                            speak(reply)
                                        } else if (crosswalkGuidanceActive && lowerText.isCrosswalkScanResultRequest()) {
                                            scanCrosswalkNow()
                                        } else if (lowerText.isSceneDescriptionRequest()) {
                                            describeCurrentScene(text)
                                        } else if (lowerText.isCrossingRequest()) {
                                            startCrosswalkGuidance()
                                        } else if (lowerText.contains("stop crossing") || lowerText.contains("stop guidance")) {
                                            stopCrosswalkGuidance()
                                        } else if (lowerText.contains("default") && (lowerText.contains("call") || lowerText.contains("phone") || lowerText.contains("dialer"))) {
                                            val reply = requestDefaultPhoneApp(context)
                                            chatMessages.add(ChatMessage(reply, false))
                                            speak(reply)
                                        } else if (lowerText.startsWith("call ") || lowerText.startsWith("dial ") || lowerText.contains(" call ")) {
                                            val reply = executeCallCommand(context, text, friends)
                                            chatMessages.add(ChatMessage(reply, false))
                                            speak(reply)
                                        } else if (text.looksLikeMobileIntent()) {
                                            resolveVoiceIntent(context, text) { action ->
                                                if (action.intent.equals("OPEN", ignoreCase = true) && action.target.isNotBlank()) {
                                                    lastAppTarget = action.target
                                                }
                                                val reply = executeMobileIntent(context, action)
                                                chatMessages.add(ChatMessage(reply, false))
                                                speak(reply)
                                            }
                                        } else {
                                            getAIResponse(context, text, chatMessages.toList()) { aiReply ->
                                                chatMessages.add(ChatMessage(aiReply, false))
                                                speak(aiReply)
                                            }
                                        }
                                    }, { status ->
                                        if (status != "Listening...") {
                                            chatMessages.add(ChatMessage(status, false))
                                        }
                                        if (status.contains("permission", true) ||
                                            status.contains("failed", true) ||
                                            status.contains("unavailable", true) ||
                                            status.contains("internet", true)
                                        ) {
                                            speak(status)
                                        }
                                    })
                                }
                            )
                        }
                    }
                    AppDestinations.FAVORITES -> FriendsScreen(
                        friends = friends,
                        speak = speak,
                        onRefresh = { friends = loadKnownFriends(context) }
                    )
                    AppDestinations.FACES -> FaceRecognitionScreen(
                        speak = speak,
                        friends = friends,
                        onFriendsChanged = { friends = loadKnownFriends(context) }
                    )
                    AppDestinations.PROFILE -> {
                        if (isEditing) {
                            EditProfileScreen(profile, onSave = { onProfileUpdate(it); isEditing = false }, onCancel = { isEditing = false })
                        } else {
                            ProfileViewScreen(profile, onEditClick = { isEditing = true })
                        }
                    }
                }
            }
        }
    }
}

// --- UI Components ---

@Composable
fun ChatSection(messages: List<ChatMessage>, modifier: Modifier, onMicClick: () -> Unit) {
    Column(
        modifier
            .background(MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.5f))
            .pointerInput(Unit) {
                detectTapGestures(onDoubleTap = { onMicClick() })
            }
    ) {
        Row(Modifier.fillMaxWidth().padding(8.dp), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
            Text("Conversation", style = MaterialTheme.typography.titleMedium)
            IconButton(onClick = onMicClick) {
                Icon(Icons.Default.Mic, contentDescription = "Listen", tint = MaterialTheme.colorScheme.primary)
            }
        }
        HorizontalDivider()
        LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(8.dp), reverseLayout = true) {
            items(messages.reversed()) { msg ->
                val alignment = if (msg.isUser) Alignment.End else Alignment.Start
                val bgColor = if (msg.isUser) MaterialTheme.colorScheme.primaryContainer else MaterialTheme.colorScheme.secondaryContainer
                Column(Modifier.fillMaxWidth(), horizontalAlignment = alignment) {
                    Surface(
                        color = bgColor,
                        shape = RoundedCornerShape(8.dp),
                        modifier = Modifier.padding(vertical = 4.dp)
                    ) {
                        Text(msg.text, Modifier.padding(8.dp), fontSize = 14.sp)
                    }
                }
            }
        }
    }
}

@Composable
fun ProfileViewScreen(p: UserProfile, onEditClick: () -> Unit) {
    Column(Modifier.fillMaxSize().padding(24.dp).verticalScroll(rememberScrollState())) {
        Row(Modifier.fillMaxWidth(), Arrangement.SpaceBetween, Alignment.CenterVertically) {
            Text("My Profile", fontSize = 28.sp, fontWeight = FontWeight.Bold)
            IconButton(onClick = onEditClick) { Icon(Icons.Default.Edit, "Edit") }
        }
        Spacer(Modifier.height(16.dp))
        ProfileInfoItem("Full Name", p.name)
        ProfileInfoItem("DOB", p.dob)
        ProfileInfoItem("Phone", p.mobile)
        ProfileInfoItem("Address", p.address)
        HorizontalDivider(Modifier.padding(vertical = 12.dp))
        Text("Health & Emergency", fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.primary)
        ProfileInfoItem("Blood Group", p.bloodGroup)
        ProfileInfoItem("Emergency Contact", "${p.emergencyContactName} (${p.emergencyContactPhone})")
        ProfileInfoItem("Medical Notes", p.allergies)
    }
}

@Composable
fun ProfileInfoItem(label: String, value: String) {
    Column(Modifier.padding(vertical = 8.dp)) {
        Text(label, fontSize = 12.sp, color = Color.Gray)
        Text(value.ifBlank { "Not set" }, fontSize = 18.sp, fontWeight = FontWeight.Medium)
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun EditProfileScreen(p: UserProfile, onSave: (UserProfile) -> Unit, onCancel: () -> Unit) {
    var name by remember { mutableStateOf(p.name) }
    var dob by remember { mutableStateOf(p.dob) }
    var mobile by remember { mutableStateOf(p.mobile) }
    var address by remember { mutableStateOf(p.address) }
    var blood by remember { mutableStateOf(p.bloodGroup) }
    var eName by remember { mutableStateOf(p.emergencyContactName) }
    var ePhone by remember { mutableStateOf(p.emergencyContactPhone) }
    var allergies by remember { mutableStateOf(p.allergies) }

    Column(Modifier.fillMaxSize().padding(16.dp).verticalScroll(rememberScrollState())) {
        Text("Edit Profile", fontSize = 22.sp, fontWeight = FontWeight.Bold)
        OutlinedTextField(value = name, onValueChange = { name = it }, label = { Text("Name") }, modifier = Modifier.fillMaxWidth())
        OutlinedTextField(value = dob, onValueChange = { dob = it }, label = { Text("DOB (DD/MM/YYYY)") }, modifier = Modifier.fillMaxWidth())
        OutlinedTextField(value = mobile, onValueChange = { mobile = it }, label = { Text("Mobile") }, modifier = Modifier.fillMaxWidth())
        OutlinedTextField(value = address, onValueChange = { address = it }, label = { Text("Address") }, modifier = Modifier.fillMaxWidth())
        Spacer(Modifier.height(16.dp))
        Text("Medical/Emergency")
        OutlinedTextField(value = blood, onValueChange = { blood = it }, label = { Text("Blood Group") }, modifier = Modifier.fillMaxWidth())
        OutlinedTextField(value = eName, onValueChange = { eName = it }, label = { Text("Emergency Name") }, modifier = Modifier.fillMaxWidth())
        OutlinedTextField(value = ePhone, onValueChange = { ePhone = it }, label = { Text("Emergency Phone") }, modifier = Modifier.fillMaxWidth())
        OutlinedTextField(value = allergies, onValueChange = { allergies = it }, label = { Text("Medical Notes") }, modifier = Modifier.fillMaxWidth(), minLines = 2)

        Row(Modifier.fillMaxWidth().padding(top = 16.dp), Arrangement.SpaceEvenly) {
            TextButton(onClick = onCancel) { Text("Cancel") }
            Button(onClick = {
                onSave(p.copy(name=name, dob=dob, mobile=mobile, address=address, bloodGroup=blood, emergencyContactName=eName, emergencyContactPhone=ePhone, allergies=allergies))
            }) { Text("Save") }
        }
    }
}

@Composable
fun RegistrationScreen(onRegistrationSubmitted: (String, String, String, String) -> Unit) {
    var name by remember { mutableStateOf("") }
    var mobile by remember { mutableStateOf("") }
    var address by remember { mutableStateOf("") }
    Column(Modifier.fillMaxSize().padding(16.dp), Arrangement.Center, Alignment.CenterHorizontally) {
        Text("Welcome to VoiceMate", fontSize = 24.sp, fontWeight = FontWeight.Bold)
        OutlinedTextField(value = name, onValueChange = { name = it }, label = { Text("Full Name") })
        OutlinedTextField(value = mobile, onValueChange = { mobile = it }, label = { Text("Mobile") })
        OutlinedTextField(value = address, onValueChange = { address = it }, label = { Text("Address") })
        Button(onClick = { onRegistrationSubmitted(name, "", mobile, address) }, Modifier.padding(top = 16.dp)) { Text("Register") }
    }
}

@Composable
fun FriendsScreen(
    friends: List<FriendContact>,
    speak: (String) -> Unit,
    onRefresh: () -> Unit
) {
    val context = LocalContext.current
    var editingFriend by remember { mutableStateOf<FriendContact?>(null) }
    var deletingFriend by remember { mutableStateOf<FriendContact?>(null) }
    var isDeleting by remember { mutableStateOf(false) }
    Column(
        Modifier
            .fillMaxSize()
            .padding(16.dp)
    ) {
        Row(
            Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text("Friends", fontSize = 28.sp, fontWeight = FontWeight.Bold)
            IconButton(onClick = {
                onRefresh()
                speak("Refreshing saved friends.")
            }) {
                Icon(Icons.Default.Refresh, contentDescription = "Refresh friends")
            }
        }
        Text(
            "Saved faces and contact information",
            color = MaterialTheme.colorScheme.onSurfaceVariant
        )
        Spacer(Modifier.height(8.dp))
        OutlinedButton(
            onClick = {
                val reply = requestDefaultPhoneApp(context)
                speak(reply)
            },
            modifier = Modifier.fillMaxWidth()
        ) {
            Icon(Icons.Default.Call, contentDescription = null)
            Spacer(Modifier.width(8.dp))
            Text(if (isDefaultPhoneApp(context)) "Default calling app" else "Make default calling app")
        }
        Spacer(Modifier.height(12.dp))

        if (friends.isEmpty()) {
            Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                Text("No saved friends yet.")
            }
            return@Column
        }

        LazyColumn(
            modifier = Modifier.fillMaxSize(),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            items(friends) { friend ->
                val localFace = remember(friend.imageBase64) { decodeBase64Bitmap(friend.imageBase64) }
                Surface(
                    color = MaterialTheme.colorScheme.secondaryContainer,
                    shape = RoundedCornerShape(8.dp),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Row(
                        Modifier.fillMaxWidth().padding(12.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(12.dp)
                    ) {
                        if (localFace != null) {
                            Image(
                                bitmap = localFace.asImageBitmap(),
                                contentDescription = "${friend.name} face",
                                modifier = Modifier.size(56.dp).clip(CircleShape),
                                contentScale = ContentScale.Crop
                            )
                        } else {
                            Icon(Icons.Default.Person, contentDescription = null, modifier = Modifier.size(56.dp))
                        }
                        Column(Modifier.weight(1f)) {
                            Text(friend.name, fontWeight = FontWeight.Bold)
                            Text(friend.relation.ifBlank { "Relationship not set" })
                            Text(friend.contactNumber.ifBlank { "Phone number not set" })
                        }
                        IconButton(onClick = {
                            val reply = executeCallCommand(context, "call ${friend.name}", friends)
                            speak(reply)
                        }) {
                            Icon(Icons.Default.Call, contentDescription = "Call ${friend.name}")
                        }
                        IconButton(onClick = { editingFriend = friend }) {
                            Icon(Icons.Default.Edit, contentDescription = "Edit ${friend.name}")
                        }
                        IconButton(onClick = { deletingFriend = friend }) {
                            Icon(Icons.Default.Delete, contentDescription = "Delete ${friend.name}")
                        }
                    }
                }
            }
        }
    }

    editingFriend?.let { friend ->
        EditFriendDialog(
            friend = friend,
            onDismiss = { editingFriend = null },
            onSave = { updated ->
                saveKnownFriend(context, updated)
                editingFriend = null
                onRefresh()
                speak("Updated ${updated.name}.")
            }
        )
    }

    deletingFriend?.let { friend ->
        AlertDialog(
            onDismissRequest = { if (!isDeleting) deletingFriend = null },
            title = { Text("Delete ${friend.name}?") },
            text = { Text("This removes the name, relation, phone number, saved image, and face-recognition data permanently.") },
            confirmButton = {
                TextButton(
                    enabled = !isDeleting,
                    onClick = {
                        isDeleting = true
                        deleteKnownFace(context, friend.id) { payload ->
                            isDeleting = false
                            if (payload.optBoolean("ok", false)) {
                                deleteKnownFriend(context, friend.id)
                                deletingFriend = null
                                onRefresh()
                                speak("Deleted ${friend.name} and all saved data.")
                            } else {
                                speak(payload.optString("message", "Could not delete saved face data."))
                            }
                        }
                    }
                ) { Text(if (isDeleting) "Deleting" else "Delete") }
            },
            dismissButton = {
                TextButton(enabled = !isDeleting, onClick = { deletingFriend = null }) {
                    Text("Cancel")
                }
            }
        )
    }
}

@Composable
fun EditFriendDialog(
    friend: FriendContact,
    onDismiss: () -> Unit,
    onSave: (FriendContact) -> Unit
) {
    var name by remember(friend.id) { mutableStateOf(friend.name) }
    var relation by remember(friend.id) { mutableStateOf(friend.relation) }
    var contactNumber by remember(friend.id) { mutableStateOf(friend.contactNumber) }

    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Edit friend") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedTextField(
                    value = name,
                    onValueChange = { name = it },
                    label = { Text("Name") },
                    singleLine = true
                )
                OutlinedTextField(
                    value = relation,
                    onValueChange = { relation = it },
                    label = { Text("Relation") },
                    singleLine = true
                )
                OutlinedTextField(
                    value = contactNumber,
                    onValueChange = { contactNumber = it },
                    label = { Text("Phone number") },
                    singleLine = true
                )
            }
        },
        confirmButton = {
            TextButton(
                enabled = name.isNotBlank(),
                onClick = {
                    onSave(
                        friend.copy(
                            name = name.trim(),
                            relation = relation.trim(),
                            contactNumber = contactNumber.trim()
                        )
                    )
                }
            ) { Text("Save") }
        },
        dismissButton = { TextButton(onClick = onDismiss) { Text("Cancel") } }
    )
}

@Composable
fun FaceRecognitionScreen(
    speak: (String) -> Unit,
    friends: List<FriendContact> = emptyList(),
    onFriendsChanged: () -> Unit = {},
    title: String = "Known Faces",
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    var previewView by remember { mutableStateOf<PreviewView?>(null) }
    var name by remember { mutableStateOf("") }
    var relation by remember { mutableStateOf("") }
    var contactNumber by remember { mutableStateOf("") }
    var status by remember { mutableStateOf("Ready to recognize or add a known face.") }
    var isBusy by remember { mutableStateOf(false) }

    Column(modifier.fillMaxSize().verticalScroll(rememberScrollState())) {
        FaceCameraPreview(
            modifier = Modifier.fillMaxWidth().aspectRatio(1f),
            speak = speak,
            onPreviewReady = { previewView = it }
        )

        Column(Modifier.fillMaxWidth().padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Text(title, fontSize = 24.sp, fontWeight = FontWeight.Bold)
            Text(status, color = MaterialTheme.colorScheme.onSurfaceVariant)

            OutlinedTextField(
                value = name,
                onValueChange = { name = it },
                label = { Text("Name") },
                modifier = Modifier.fillMaxWidth(),
                singleLine = true
            )
            OutlinedTextField(
                value = relation,
                onValueChange = { relation = it },
                label = { Text("Relation") },
                modifier = Modifier.fillMaxWidth(),
                singleLine = true
            )
            OutlinedTextField(
                value = contactNumber,
                onValueChange = { contactNumber = it },
                label = { Text("Contact number") },
                modifier = Modifier.fillMaxWidth(),
                singleLine = true
            )

            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                Button(
                    enabled = !isBusy,
                    onClick = {
                        val frame = previewView?.bitmap
                        if (frame == null) {
                            status = "Camera frame is not ready."
                            speak(status)
                            return@Button
                        }
                        if (name.isBlank() || relation.isBlank() || contactNumber.isBlank()) {
                            status = "Enter name, relationship, and contact number before saving a friend."
                            speak(status)
                            return@Button
                        }
                        isBusy = true
                        status = "Saving friend on this phone."
                        speak(status)
                        val friendId = UUID.randomUUID().toString()
                        val imageBase64 = frame.toBase64Jpeg()
                        val friend = FriendContact(
                            id = friendId,
                            name = name.trim(),
                            relation = relation.trim(),
                            contactNumber = contactNumber.trim(),
                            imageBase64 = imageBase64
                        )
                        saveKnownFriend(context, friend)
                        onFriendsChanged()
                        enrollKnownFace(context, frame, friendId) { message ->
                            isBusy = false
                            status = "Saved ${friend.name} on this phone. $message"
                            onFriendsChanged()
                            speak(status)
                        }
                    },
                    modifier = Modifier.weight(1f)
                ) {
                    Icon(Icons.Default.PersonAdd, contentDescription = null)
                    Spacer(Modifier.width(8.dp))
                    Text("Add")
                }

                Button(
                    enabled = !isBusy,
                    onClick = {
                        val frame = previewView?.bitmap
                        if (frame == null) {
                            status = "Camera frame is not ready."
                            speak(status)
                            return@Button
                        }
                        isBusy = true
                        status = "Recognizing face."
                        speak(status)
                        recognizeKnownFace(context, frame) { result ->
                            isBusy = false
                            val matchedFriend = friends.firstOrNull { it.id == result.friendId }
                            status = if (result.recognized && matchedFriend != null) {
                                "${matchedFriend.name} recognized. Relation: ${matchedFriend.relation}."
                            } else {
                                result.speech
                            }
                            speak(status)
                        }
                    },
                    modifier = Modifier.weight(1f)
                ) {
                    Icon(Icons.Default.Face, contentDescription = null)
                    Spacer(Modifier.width(8.dp))
                    Text("Recognize")
                }
            }
        }
    }
}

@Composable
fun FaceCameraPreview(
    modifier: Modifier = Modifier,
    speak: (String) -> Unit,
    onPreviewReady: (PreviewView) -> Unit
) {
    val lifecycleOwner = LocalLifecycleOwner.current
    val context = LocalContext.current
    val cameraProviderFuture = remember { ProcessCameraProvider.getInstance(context) }
    val previewView = remember { PreviewView(context) }
    var lensFacing by remember { mutableStateOf(CameraSelector.LENS_FACING_BACK) }

    LaunchedEffect(previewView) {
        onPreviewReady(previewView)
    }

    fun flipCamera() {
        lensFacing = if (lensFacing == CameraSelector.LENS_FACING_BACK)
            CameraSelector.LENS_FACING_FRONT
        else
            CameraSelector.LENS_FACING_BACK
        val text = if (lensFacing == CameraSelector.LENS_FACING_BACK) "Back camera" else "Front camera"
        speak(text)
    }

    Box(
        modifier = modifier
            .background(Color.Black)
            .pointerInput(Unit) {
                detectTapGestures(onDoubleTap = { flipCamera() })
            }
    ) {
        AndroidView(factory = { previewView }, modifier = Modifier.fillMaxSize())

        LaunchedEffect(lensFacing) {
            val cameraProvider = cameraProviderFuture.get()
            val preview = Preview.Builder().build().also { it.setSurfaceProvider(previewView.surfaceProvider) }
            val selector = CameraSelector.Builder().requireLensFacing(lensFacing).build()
            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(lifecycleOwner, selector, preview)
            } catch (e: Exception) {
                Log.e("FaceCamera", "Binding failed", e)
            }
        }
    }
}

@Composable
fun CameraPreview(
    modifier: Modifier = Modifier,
    speak: (String) -> Unit,
    onPreviewReady: (PreviewView) -> Unit = {}
) {
    val lifecycleOwner = LocalLifecycleOwner.current
    val context = LocalContext.current
    val cameraProviderFuture = remember { ProcessCameraProvider.getInstance(context) }
    val previewView = remember { PreviewView(context) }
    var lensFacing by remember { mutableStateOf(CameraSelector.LENS_FACING_BACK) }

    LaunchedEffect(previewView) {
        onPreviewReady(previewView)
    }

    fun flipCamera() {
        lensFacing = if (lensFacing == CameraSelector.LENS_FACING_BACK)
            CameraSelector.LENS_FACING_FRONT
        else
            CameraSelector.LENS_FACING_BACK
        val text = if (lensFacing == CameraSelector.LENS_FACING_BACK) "Back camera" else "Front camera"
        speak(text)
    }

    Box(
        modifier = modifier
            .background(Color.Black)
            .pointerInput(Unit) {
                detectTapGestures(onDoubleTap = { flipCamera() })
            }
    ) {
        AndroidView(factory = { previewView }, modifier = Modifier.fillMaxSize())

        LaunchedEffect(lensFacing) {
            val cameraProvider = cameraProviderFuture.get()
            val preview = Preview.Builder().build().also { it.setSurfaceProvider(previewView.surfaceProvider) }
            val selector = CameraSelector.Builder().requireLensFacing(lensFacing).build()
            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(lifecycleOwner, selector, preview)
            } catch (e: Exception) {
                Log.e("Camera", "Binding failed", e)
            }
        }
    }
}

@Composable
fun PermissionRequestScreen(onRequest: () -> Unit) {
    Column(Modifier.fillMaxSize(), Arrangement.Center, Alignment.CenterHorizontally) {
        Text("Permissions required for Camera and AI Chat.")
        Button(onClick = onRequest) { Text("Grant Access") }
    }
}

// --- Storage Helpers ---
fun saveProfile(context: Context, profile: UserProfile, isRegistered: Boolean) {
    val sp = context.getSharedPreferences("VoiceMatePrefs", Context.MODE_PRIVATE)
    sp.edit().apply {
        putString("name", profile.name); putString("dob", profile.dob)
        putString("mobile", profile.mobile); putString("address", profile.address)
        putString("bloodGroup", profile.bloodGroup); putString("emergencyName", profile.emergencyContactName)
        putString("emergencyPhone", profile.emergencyContactPhone); putString("allergies", profile.allergies)
        putBoolean("isRegistered", isRegistered); apply()
    }
}

fun getSavedProfile(context: Context): Pair<UserProfile, Boolean> {
    val sp = context.getSharedPreferences("VoiceMatePrefs", Context.MODE_PRIVATE)
    val profile = UserProfile(
        name = sp.getString("name", "") ?: "",
        dob = sp.getString("dob", "") ?: "",
        mobile = sp.getString("mobile", "") ?: "",
        address = sp.getString("address", "") ?: "",
        bloodGroup = sp.getString("bloodGroup", "") ?: "",
        emergencyContactName = sp.getString("emergencyName", "") ?: "",
        emergencyContactPhone = sp.getString("emergencyPhone", "") ?: "",
        allergies = sp.getString("allergies", "") ?: ""
    )
    return Pair(profile, sp.getBoolean("isRegistered", false))
}

fun saveKnownFriend(context: Context, friend: FriendContact) {
    val friends = loadKnownFriends(context).toMutableList()
    val existingIndex = friends.indexOfFirst { it.id == friend.id }
    if (existingIndex >= 0) {
        friends[existingIndex] = friend
    } else {
        friends.add(friend)
    }
    saveKnownFriends(context, friends)
}

fun deleteKnownFriend(context: Context, friendId: String) {
    val friends = loadKnownFriends(context).filterNot { it.id == friendId }
    saveKnownFriends(context, friends)
}

fun loadKnownFriends(context: Context): List<FriendContact> {
    val sp = context.getSharedPreferences("VoiceMatePrefs", Context.MODE_PRIVATE)
    val raw = sp.getString("friends", "[]") ?: "[]"
    return try {
        val items = JSONArray(raw)
        List(items.length()) { index ->
            val item = items.optJSONObject(index) ?: JSONObject()
            FriendContact(
                id = item.optString("id"),
                name = item.optString("name"),
                relation = item.optString("relation"),
                contactNumber = item.optString("contactNumber"),
                imageBase64 = item.optString("imageBase64")
            )
        }.filter { it.id.isNotBlank() && it.name.isNotBlank() }
    } catch (e: Exception) {
        emptyList()
    }
}

private fun saveKnownFriends(context: Context, friends: List<FriendContact>) {
    val items = JSONArray()
    friends.forEach { friend ->
        items.put(
            JSONObject()
                .put("id", friend.id)
                .put("name", friend.name)
                .put("relation", friend.relation)
                .put("contactNumber", friend.contactNumber)
                .put("imageBase64", friend.imageBase64)
        )
    }
    context.getSharedPreferences("VoiceMatePrefs", Context.MODE_PRIVATE)
        .edit()
        .putString("friends", items.toString())
        .apply()
}

fun decodeBase64Bitmap(imageBase64: String): Bitmap? {
    return try {
        val raw = Base64.decode(imageBase64, Base64.NO_WRAP)
        BitmapFactory.decodeByteArray(raw, 0, raw.size)
    } catch (e: Exception) {
        null
    }
}

enum class AppDestinations(val label: String, val icon: ImageVector) {
    HOME("Home", Icons.Default.Home),
    FAVORITES("Friends", Icons.Default.Favorite),
    FACES("Faces", Icons.Default.Face),
    PROFILE("Profile", Icons.Default.AccountCircle),
}

