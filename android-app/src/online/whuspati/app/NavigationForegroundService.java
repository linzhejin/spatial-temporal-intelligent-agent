package online.whuspati.app;

import android.Manifest;
import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.content.pm.ServiceInfo;
import android.location.Location;
import android.location.LocationListener;
import android.location.LocationManager;
import android.os.Build;
import android.os.Bundle;
import android.os.IBinder;
import android.util.Log;

/** Keeps native location updates alive while the navigation screen is locked or backgrounded. */
public final class NavigationForegroundService extends Service implements LocationListener {
    public static final String ACTION_START = "online.whuspati.app.navigation.START";
    public static final String ACTION_STOP = "online.whuspati.app.navigation.STOP";

    private static final String TAG = "WhuNavigationService";
    private static final String CHANNEL_ID = "navigation_guidance";
    private static final int NOTIFICATION_ID = 7101;

    private LocationManager locationManager;
    private Location lastGpsFix;
    private Location lastNetworkFix;

    @Override
    public void onCreate() {
        super.onCreate();
        createNotificationChannel();
        locationManager = (LocationManager) getSystemService(Context.LOCATION_SERVICE);
        MainActivity.setNavigationServiceActive(true);
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        if (intent != null && ACTION_STOP.equals(intent.getAction())) {
            stopSelf();
            return START_NOT_STICKY;
        }
        if (Build.VERSION.SDK_INT >= 29) {
            startForeground(NOTIFICATION_ID, buildNotification(), ServiceInfo.FOREGROUND_SERVICE_TYPE_LOCATION);
        } else {
            startForeground(NOTIFICATION_ID, buildNotification());
        }
        startLocationUpdates();
        // Navigation state lives in the WebView; do not resurrect an empty zombie
        // notification after Android has killed the whole application process.
        return START_NOT_STICKY;
    }

    private void startLocationUpdates() {
        if (locationManager == null) {
            Log.w(TAG, "LocationManager unavailable");
            return;
        }
        if (checkSelfPermission(Manifest.permission.ACCESS_FINE_LOCATION) != PackageManager.PERMISSION_GRANTED
                && checkSelfPermission(Manifest.permission.ACCESS_COARSE_LOCATION) != PackageManager.PERMISSION_GRANTED) {
            Log.w(TAG, "Location permission is unavailable");
            return;
        }
        try {
            if (locationManager.isProviderEnabled(LocationManager.GPS_PROVIDER)) {
                locationManager.requestLocationUpdates(LocationManager.GPS_PROVIDER, 1000L, 0f, this);
                Location last = locationManager.getLastKnownLocation(LocationManager.GPS_PROVIDER);
                if (last != null) lastGpsFix = last;
            }
        } catch (SecurityException | IllegalArgumentException e) {
            Log.w(TAG, "GPS updates unavailable", e);
        }
        try {
            if (locationManager.isProviderEnabled(LocationManager.NETWORK_PROVIDER)) {
                locationManager.requestLocationUpdates(LocationManager.NETWORK_PROVIDER, 2000L, 0f, this);
                Location last = locationManager.getLastKnownLocation(LocationManager.NETWORK_PROVIDER);
                if (last != null) lastNetworkFix = last;
            }
        } catch (SecurityException | IllegalArgumentException e) {
            Log.w(TAG, "Network location updates unavailable", e);
        }
        emitFreshFix();
    }

    @Override
    public void onLocationChanged(Location location) {
        if (location == null) return;
        if (LocationManager.GPS_PROVIDER.equals(location.getProvider())) lastGpsFix = new Location(location);
        else lastNetworkFix = new Location(location);
        emitFreshFix();
    }

    private void emitFreshFix() {
        long now = System.currentTimeMillis();
        Location fix = lastGpsFix != null && now - lastGpsFix.getTime() <= 6000L
                ? lastGpsFix : lastNetworkFix;
        if (fix == null || now - fix.getTime() > 15000L) return;
        double heading = fix.hasBearing() ? fix.getBearing() : Double.NaN;
        double speed = fix.hasSpeed() ? fix.getSpeed() : 0.0;
        double accuracy = fix.hasAccuracy() ? fix.getAccuracy() : 0.0;
        String provider = fix.getProvider() == null ? "unknown" : fix.getProvider();
        MainActivity.dispatchNavigationFix(fix.getLatitude(), fix.getLongitude(), accuracy,
                speed, heading, fix.getTime(), provider);
    }

    private void createNotificationChannel() {
        if (Build.VERSION.SDK_INT < 26) return;
        NotificationChannel channel = new NotificationChannel(
                CHANNEL_ID, "导航播报", NotificationManager.IMPORTANCE_LOW);
        channel.setDescription("导航期间保持定位并提示路线变化");
        channel.setSound(null, null);
        NotificationManager manager = (NotificationManager) getSystemService(NOTIFICATION_SERVICE);
        if (manager != null) manager.createNotificationChannel(channel);
    }

    private Notification buildNotification() {
        Intent open = new Intent(this, MainActivity.class);
        open.addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP | Intent.FLAG_ACTIVITY_CLEAR_TOP);
        PendingIntent openPending = PendingIntent.getActivity(this, 7101, open,
                PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE);
        Intent stop = new Intent(this, NavigationForegroundService.class).setAction(ACTION_STOP);
        PendingIntent stopPending = PendingIntent.getService(this, 7102, stop,
                PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE);
        Notification.Builder builder = Build.VERSION.SDK_INT >= 26
                ? new Notification.Builder(this, CHANNEL_ID) : new Notification.Builder(this);
        return builder.setSmallIcon(android.R.drawable.ic_dialog_map)
                .setContentTitle("珞珈智行正在导航")
                .setContentText("定位与路线引导运行中")
                .setContentIntent(openPending)
                .setCategory(Notification.CATEGORY_NAVIGATION)
                .setOngoing(true)
                .setOnlyAlertOnce(true)
                .addAction(android.R.drawable.ic_media_pause, "结束导航", stopPending)
                .build();
    }

    @Override
    public void onDestroy() {
        if (locationManager != null) {
            try { locationManager.removeUpdates(this); }
            catch (SecurityException e) { Log.w(TAG, "remove location updates failed", e); }
        }
        stopForeground(true);
        MainActivity.setNavigationServiceActive(false);
        MainActivity.dispatchNavigationServiceStopped();
        super.onDestroy();
    }

    @Override public IBinder onBind(Intent intent) { return null; }
    @Override public void onProviderEnabled(String provider) { }
    @Override public void onProviderDisabled(String provider) { }
    @Override public void onStatusChanged(String provider, int status, Bundle extras) { }
}
