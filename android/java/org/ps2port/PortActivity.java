/*
 * A port's Android activity: SDL's, with the player's disc images chosen in
 * the system's file picker (and kept: asked for once), the files a PC port
 * keeps beside its executable in the app's own folder (shown in the system's
 * Files app: PortFiles), and on-screen controls over the picture - off until
 * the small button at the top, or the game's setting, shows them.
 *
 * The native side (engine/host/src/main.cpp, __ANDROID__) asks for the discs
 * with keptDisc(), askDisc() and keepDisc() from its own thread, and is told
 * what the touch controls hold through nativeTouchPad().
 */
package org.ps2port;

import android.app.ActivityManager;
import android.app.AlertDialog;
import android.app.ApplicationExitInfo;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.ApplicationInfo;
import android.content.res.Configuration;
import android.content.pm.PackageManager;
import android.database.Cursor;
import android.net.Uri;
import android.net.wifi.WifiManager;
import android.os.Build;
import android.os.Bundle;
import android.os.ParcelFileDescriptor;
import android.provider.OpenableColumns;
import android.util.Log;
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorEventListener;
import android.hardware.SensorManager;
import android.view.Surface;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowManager;
import android.widget.Toast;

import org.libsdl.app.SDLActivity;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.PrintWriter;
import java.util.HashMap;
import java.util.Map;

public class PortActivity extends SDLActivity {
    private static final String TAG = "ps2port";
    private static final int PICK_DISC = 0x5032;
    private static final String KEY_TOUCH = "touch_controls";

    private final Object picking = new Object();
    private Uri picked;                 // the picker's answer (null: cancelled)
    private boolean answered;
    private Uri asked;                  // the image askDisc gave last, not kept yet
    private ParcelFileDescriptor askedFile;
    // The kept images' files, by their setting: open while the game runs.
    private final Map<String, ParcelFileDescriptor> discs = new HashMap<>();

    private TouchControls touch;

    /* The game's library (SDL built into it). */
    @Override
    protected String[] getLibraries() {
        String library = "main";
        try {
            ApplicationInfo info = getPackageManager().getApplicationInfo(getPackageName(), PackageManager.GET_META_DATA);
            if (info.metaData != null && info.metaData.getString("ps2port.library") != null)
                library = info.metaData.getString("ps2port.library");
        } catch (PackageManager.NameNotFoundException ignored) {
        }
        return new String[] {library};
    }

    /* The folder the port keeps its files in (pc_settings.ini, the memory
       card, the log, a texture pack, custom songs): the app's own on the
       shared storage, which a file manager or a PC over USB can reach. */
    @Override
    protected String[] getArguments() {
        File dir = getExternalFilesDir(null);
        if (dir == null) dir = getFilesDir();
        dir.mkdirs();
        return new String[] {"--android-home", dir.getAbsolutePath()};
    }

    private WifiManager.MulticastLock lanLock;

    @Override
    protected void onDestroy() {
        if (lanLock != null && lanLock.isHeld()) lanLock.release();
        super.onDestroy();
    }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        if (mLayout == null) return;      // SDL refused to start (its own message shown)
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);     // (a controller's presses wake no screen)
        sayLastExit();
        touch = new TouchControls(this);
        mLayout.addView(touch, new ViewGroup.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT,
                                                          ViewGroup.LayoutParams.MATCH_PARENT));
        SharedPreferences prefs = getPreferences(MODE_PRIVATE);
        final boolean shown = prefs.getBoolean(KEY_TOUCH, false);
        touch.setShown(shown);
        nativeTouchShown(shown);
        tellKeyboard(getResources().getConfiguration());
        // LAN play: the Wi-Fi's broadcasts let in (a lobby found by a UDP
        // broadcast; many phones' Wi-Fi drops them otherwise).
        try {
            WifiManager wifi = (WifiManager) getApplicationContext().getSystemService(WIFI_SERVICE);
            if (wifi != null) {
                lanLock = wifi.createMulticastLock("ps2port-lan");
                lanLock.setReferenceCounted(false);
                lanLock.acquire();
            }
        } catch (RuntimeException e) {
            Log.w(TAG, "no multicast lock: " + e);
        }
        touch.setListener(new TouchControls.Listener() {
            @Override public void onPad(int buttons, int lx, int ly, int rx, int ry) {
                nativeTouchPad(buttons, lx, ly, rx, ry);
            }
            @Override public void onShownChanged(boolean shown) {
                getPreferences(MODE_PRIVATE).edit().putBoolean(KEY_TOUCH, shown).apply();
                nativeTouchPad(0, 0x80, 0x80, 0x80, 0x80);
                nativeTouchShown(shown);
            }
        });
    }

    /* The touch controls shown or hidden from the game's settings (called
       from native, on the game's thread): as the toggle button does. */
    public void setTouchShown(final boolean on) {
        runOnUiThread(new Runnable() {
            @Override public void run() {
                if (touch == null) return;
                touch.setShown(on);
                getPreferences(MODE_PRIVATE).edit().putBoolean(KEY_TOUCH, on).apply();
                nativeTouchPad(0, 0x80, 0x80, 0x80, 0x80);
                nativeTouchShown(on);
            }
        });
    }

    /* Whether a physical keyboard is attached (its key bindings shown then):
       told to native at the start and as it changes - asked from the game's
       thread it could not be (a fiber's stack, which ART takes for overflow). */
    private void tellKeyboard(Configuration config) {
        nativeKeyboard(config.keyboard == Configuration.KEYBOARD_QWERTY
                       && config.hardKeyboardHidden != Configuration.HARDKEYBOARDHIDDEN_YES);
    }

    @Override
    public void onConfigurationChanged(Configuration config) {
        super.onConfigurationChanged(config);
        tellKeyboard(config);
    }

    /* The phone's tilt, held as a wheel (a port's gyro steering): the
       accelerometer's reading, smoothed, turned to the screen's way round,
       and its sideways part as an angle - clockwise, right side down,
       positive - told to native while the app is in front. */
    private SensorManager sensors;
    private final float[] gravity = new float[3];
    private boolean gravityKnown = false;
    private final SensorEventListener tilt = new SensorEventListener() {
        @Override public void onSensorChanged(SensorEvent event) {
            final float smoothing = 0.25f;      // of each reading taken: the hand's shake left out
            for (int i = 0; i < 3; ++i)
                gravity[i] = gravityKnown ? gravity[i] + smoothing * (event.values[i] - gravity[i]) : event.values[i];
            gravityKnown = true;
            float x;                            // the screen's x (its right), in the reading's terms
            switch (getWindowManager().getDefaultDisplay().getRotation()) {
                case Surface.ROTATION_90: x = -gravity[1]; break;
                case Surface.ROTATION_180: x = -gravity[0]; break;
                case Surface.ROTATION_270: x = gravity[1]; break;
                default: x = gravity[0]; break;
            }
            final float g = (float) Math.sqrt(gravity[0] * gravity[0] + gravity[1] * gravity[1] + gravity[2] * gravity[2]);
            if (g < 1.0f) return;               // falling, or no reading yet
            // The reading points up: right side down, the screen's x points
            // up a little less - negative.
            nativeTilt((float) Math.toDegrees(Math.asin(Math.max(-1.0f, Math.min(1.0f, -x / g)))));
        }
        @Override public void onAccuracyChanged(Sensor sensor, int accuracy) { }
    };

    @Override
    protected void onResume() {
        super.onResume();
        if (sensors == null) sensors = (SensorManager) getSystemService(SENSOR_SERVICE);
        Sensor accelerometer = sensors != null ? sensors.getDefaultSensor(Sensor.TYPE_ACCELEROMETER) : null;
        gravityKnown = false;
        if (accelerometer != null) sensors.registerListener(tilt, accelerometer, SensorManager.SENSOR_DELAY_GAME);
    }

    @Override
    protected void onPause() {
        if (sensors != null) sensors.unregisterListener(tilt);
        super.onPause();
    }

    /* How the run before ended, where the system knows (Android 11): a crash
       leaves nothing in the game's own log. last_exit.txt beside it, and the
       system's trace of a crash or a hang as last_exit_trace. */
    private void sayLastExit() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) return;
        File dir = getExternalFilesDir(null);
        ActivityManager manager = (ActivityManager) getSystemService(ACTIVITY_SERVICE);
        if (dir == null || manager == null) return;
        try {
            for (ApplicationExitInfo info : manager.getHistoricalProcessExitReasons(getPackageName(), 0, 1)) {
                try (PrintWriter out = new PrintWriter(new File(dir, "last_exit.txt"), "UTF-8")) {
                    out.println("reason " + info.getReason() + " (4 a crash in Java, 5 a crash, 6 hung, 3 memory low, 2 a signal, 1 itself, 10 the user)");
                    out.println("status " + info.getStatus() + ", importance " + info.getImportance());
                    out.println("at " + new java.util.Date(info.getTimestamp()));
                    out.println("memory " + info.getPss() / 1024 + " MB (PSS), " + info.getRss() / 1024 + " MB (RSS)");
                    out.println("description " + info.getDescription());
                }
                File trace = new File(dir, "last_exit_trace");
                trace.delete();
                try (InputStream in = info.getTraceInputStream()) {
                    if (in != null)
                        try (FileOutputStream out = new FileOutputStream(trace)) {
                            byte[] part = new byte[1 << 16];
                            for (int n; (n = in.read(part)) > 0; ) out.write(part, 0, n);
                        }
                }
            }
        } catch (Exception e) {
            Log.w(TAG, "the last exit not known: " + e);
        }
    }

    /* The game's EXIT GAME (from native, as it ends): the task gone too, or
       the system may take the end for a crash and start it again. */
    public void leave() {
        runOnUiThread(new Runnable() {
            @Override public void run() { finishAndRemoveTask(); }
        });
    }

    /* The disc images, asked for by the native side on its own thread. A path
       is "fd:N", the document's descriptor. `key`: the setting an image is
       kept under. */

    /* The image kept under `key`, "" for none (or one no longer there). */
    public String keptDisc(String key) {
        String saved = getPreferences(MODE_PRIVATE).getString(key, null);
        if (saved == null) return "";
        ParcelFileDescriptor file = open(Uri.parse(saved));
        if (file == null) return "";
        hold(key, file);
        return "fd:" + file.getFd();
    }

    /* The picker, after a word of what is wanted ("%FILE%" in `message`: the
       last file's name): the image chosen, "" when the player gives up. */
    public String askDisc(final String title, final String message) {
        final String words = message.replace("%FILE%", asked != null ? nameOf(asked) : "");
        while (true) {
            synchronized (picking) {
                answered = false;
                picked = null;
                runOnUiThread(() -> {
                    AlertDialog dialog = new AlertDialog.Builder(this, android.R.style.Theme_DeviceDefault_Dialog_Alert)
                        .setTitle(title)
                        .setMessage(words)
                        .setCancelable(false)
                        .setPositiveButton("Choose file", (d, w) -> launchPicker())
                        .setNegativeButton("Quit", (d, w) -> answer(null, true))
                        .show();
                    View choose = dialog.getButton(AlertDialog.BUTTON_POSITIVE);    // (a controller's A)
                    choose.setFocusableInTouchMode(true);
                    choose.requestFocus();
                });
                while (!answered) {
                    try { picking.wait(); } catch (InterruptedException e) { return ""; }
                }
                if (quit) return "";
                if (picked == null) continue;       // (the picker left with Back: asked again)
                asked = picked;
            }
            if (askedFile != null) try { askedFile.close(); } catch (Exception ignored) { }
            askedFile = open(asked);
            if (askedFile != null) return "fd:" + askedFile.getFd();
            runOnUiThread(() -> Toast.makeText(this, "This file cannot be opened.", Toast.LENGTH_LONG).show());
        }
    }

    /* askDisc's last answer is the disc kept under `key` from now on. */
    public void keepDisc(String key) {
        if (asked == null || askedFile == null) return;
        try {
            getContentResolver().takePersistableUriPermission(asked, Intent.FLAG_GRANT_READ_URI_PERMISSION);
        } catch (SecurityException e) {
            Log.w(TAG, "no lasting permission for " + asked + ": " + e);
        }
        getPreferences(MODE_PRIVATE).edit().putString(key, asked.toString()).apply();
        hold(key, askedFile);
        askedFile = null;
    }

    private void hold(String key, ParcelFileDescriptor file) {
        ParcelFileDescriptor before = discs.put(key, file);
        if (before != null && before != file) try { before.close(); } catch (Exception ignored) { }
    }

    private String nameOf(Uri uri) {
        try (Cursor c = getContentResolver().query(uri, new String[] {OpenableColumns.DISPLAY_NAME}, null, null, null)) {
            if (c != null && c.moveToFirst() && c.getString(0) != null) return c.getString(0);
        } catch (Exception ignored) { }
        return "The file";
    }

    private void launchPicker() {
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        intent.setType("*/*");
        intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION);
        try {
            startActivityForResult(intent, PICK_DISC);
        } catch (Exception e) {
            Toast.makeText(this, "No file picker on this device.", Toast.LENGTH_LONG).show();
            answer(null, true);
        }
    }

    private boolean quit;               // the dialog's Quit (the picker's Back asks again)

    private void answer(Uri uri, boolean quitting) {
        synchronized (picking) {
            quit = quitting;
            picked = uri;
            answered = true;
            picking.notifyAll();
        }
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        if (requestCode == PICK_DISC) {
            answer(resultCode == RESULT_OK && data != null ? data.getData() : null, false);
            return;
        }
        super.onActivityResult(requestCode, resultCode, data);
    }

    private ParcelFileDescriptor open(Uri uri) {
        try {
            ParcelFileDescriptor file = getContentResolver().openFileDescriptor(uri, "r");
            if (file != null) Log.i(TAG, "disc " + uri + " open as fd " + file.getFd() + ", " + file.getStatSize() + " bytes");
            return file;
        } catch (Exception e) {
            Log.w(TAG, "cannot open " + uri + ": " + e);
            return null;
        }
    }

    /* The touch controls' state: libpad's button bits (Select L3 R3 Start Up
       Right Down Left L2 R2 L1 R1 Triangle Circle Cross Square), the left
       and right sticks 0-255 (0x80 centred). */
    public static native void nativeTouchPad(int buttons, int lx, int ly, int rx, int ry);
    /* Whether they are shown (a controller among the game's then). */
    public static native void nativeTouchShown(boolean shown);
    /* Whether a physical keyboard is attached. */
    public static native void nativeKeyboard(boolean present);
    /* The phone's tilt as a wheel, in degrees (right side down: positive). */
    public static native void nativeTilt(float degrees);
}
