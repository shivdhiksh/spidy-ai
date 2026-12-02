package local.spidy.companion;

import android.content.Context;
import android.content.SharedPreferences;
import org.json.JSONArray;
import org.json.JSONObject;
import java.security.SecureRandom;
import java.util.Locale;
import java.util.UUID;

/** Private, bounded on-device history. Raw microphone recordings are not stored. */
final class PhoneStore {
    private final SharedPreferences prefs;
    PhoneStore(Context context) {
        // Same preference file as version 0.2, so existing pairing survives an upgrade.
        prefs = context.getSharedPreferences("CallActivity", Context.MODE_PRIVATE);
        if (!key().matches("[0-9a-f]{32}")) {
            byte[] bytes = new byte[16]; new SecureRandom().nextBytes(bytes);
            StringBuilder key = new StringBuilder();
            for (byte b : bytes) key.append(String.format(Locale.ROOT, "%02x", b & 255));
            prefs.edit().putString("pairing_key", key.toString()).apply();
        }
        if (session().isEmpty()) newConversation();
        if (PhoneApi.validAddress(address()) && !PhoneApi.isCloud(address())) {
            java.net.URI old = java.net.URI.create(address());
            if (old.getPort() != 47831) address("http://" + old.getHost() + ":47831");
        }
    }
    String key() { return prefs.getString("pairing_key", ""); }
    String address() { return prefs.getString("tailscale_address", ""); }
    void address(String value) { prefs.edit().putString("tailscale_address", value).apply(); }
    String session() { return prefs.getString("conversation", ""); }
    void select(String id) { prefs.edit().putString("conversation", id).apply(); }
    synchronized JSONArray messages() {
        try { return new JSONArray(prefs.getString("messages", "[]")); }
        catch (Exception ex) { return new JSONArray(); }
    }
    synchronized JSONArray calls() {
        try { return new JSONArray(prefs.getString("calls", "[]")); }
        catch (Exception ex) { return new JSONArray(); }
    }
    synchronized void newConversation() { select(UUID.randomUUID().toString()); }
    synchronized void add(String role, String text, String id) {
        if (text == null || text.trim().isEmpty()) return;
        try {
            JSONArray values = messages();
            values.put(new JSONObject().put("role", role).put("text", text).put("session", id).put("time", System.currentTimeMillis()));
            prefs.edit().putString("messages", tail(values, 500).toString()).apply();
        } catch (Exception ignored) { }
    }
    synchronized void call(String detail, long duration) {
        try {
            JSONArray values = calls();
            values.put(new JSONObject().put("detail", detail).put("duration", duration).put("time", System.currentTimeMillis()));
            prefs.edit().putString("calls", tail(values, 100).toString()).apply();
        } catch (Exception ignored) { }
    }
    synchronized void clear() { prefs.edit().remove("messages").remove("calls").apply(); newConversation(); }
    private JSONArray tail(JSONArray source, int max) {
        JSONArray output = new JSONArray();
        for (int i = Math.max(0, source.length()-max); i < source.length(); i++) output.put(source.opt(i));
        return output;
    }
}
