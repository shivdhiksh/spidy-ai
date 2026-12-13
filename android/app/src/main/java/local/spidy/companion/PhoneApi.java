package local.spidy.companion;

import org.json.JSONObject;
import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URI;
import java.net.URL;
import java.nio.charset.StandardCharsets;

final class PhoneApi {
    static boolean isCloud(String value) {
        try {
            URI u=URI.create(value);
            return "https".equalsIgnoreCase(u.getScheme()) && u.getHost()!=null &&
                u.getHost().matches("[a-zA-Z0-9-]+\\.[a-zA-Z0-9-]+\\.workers\\.dev") &&
                (u.getPort()==-1||u.getPort()==443) && u.getUserInfo()==null && u.getQuery()==null && u.getFragment()==null &&
                (u.getPath()==null||u.getPath().isEmpty());
        }catch(Exception ex){return false;}
    }
    static boolean validAddress(String value) {
        if(isCloud(value))return true;
        try {
            URI uri = URI.create(value); String host = uri.getHost();
            if (!"http".equalsIgnoreCase(uri.getScheme()) || host == null || uri.getPort() < 1 || uri.getPort() > 65535 ||
                uri.getUserInfo()!=null || uri.getQuery()!=null || uri.getFragment()!=null ||
                (uri.getPath()!=null && !uri.getPath().isEmpty())) return false;
            String[] octets=host.split("\\."); if(octets.length!=4) return false;
            int[] n=new int[4]; for(int i=0;i<4;i++){ if(!octets[i].matches("\\d{1,3}"))return false; n[i]=Integer.parseInt(octets[i]); if(n[i]>255)return false; }
            return n[0]==100 && n[1]>=64 && n[1]<=127;
        } catch(Exception ex) { return false; }
    }
    static HttpURLConnection open(PhoneStore store, String path, byte[] data, String callId) throws Exception {
        HttpURLConnection connection=(HttpURLConnection)new URL(store.address()+path).openConnection();
        connection.setInstanceFollowRedirects(false);
        connection.setRequestMethod("POST"); connection.setConnectTimeout(12000);
        connection.setReadTimeout(path.equals("/v1/poll")?28000:900000);
        connection.setRequestProperty("Authorization", "Bearer "+store.key());
        connection.setRequestProperty("User-Agent", "Spidy-Companion/0.6 Android");
        connection.setRequestProperty("Content-Type",callId==null?"application/json; charset=utf-8":"application/octet-stream");
        if(callId!=null){connection.setRequestProperty("X-Spidy-Call-ID",callId);connection.setRequestProperty("X-Spidy-Sample-Rate","16000");}
        connection.setDoOutput(true); connection.setFixedLengthStreamingMode(data.length);
        return connection;
    }
    static JSONObject read(HttpURLConnection connection, byte[] data) throws Exception {
        try {
            try(OutputStream out=connection.getOutputStream()){out.write(data);}
            int code=connection.getResponseCode();
            InputStream stream=code>=400?connection.getErrorStream():connection.getInputStream();
            ByteArrayOutputStream buffer=new ByteArrayOutputStream();
            if(stream!=null)try(InputStream in=stream){byte[] chunk=new byte[8192];int n;while((n=in.read(chunk))!=-1){if(buffer.size()+n>16000000)throw new Exception("Audio reply is too long.");buffer.write(chunk,0,n);}}
            JSONObject result;
            try{result=new JSONObject(buffer.toString("UTF-8"));}catch(Exception ex){throw new Exception("Update Spidy on the laptop to use this feature.");}
            if(code==503)throw new Exception("https".equals(connection.getURL().getProtocol())?result.optString("error","Spidy Cloud is still being configured."):"Waiting for laptop pairing. Enter this phone's pairing key on Spidy.");
            if(code==404)throw new Exception("Pairing key doesn't match. Pair this phone again on the laptop.");
            if(code<200||code>=300)throw new Exception(result.optString("error","Connection failed. Try again."));
            return result;
        } finally {connection.disconnect();}
    }
    static JSONObject json(PhoneStore store,String path,JSONObject body)throws Exception {
        byte[] data=body.toString().getBytes(StandardCharsets.UTF_8);
        return read(open(store,path,data,null),data);
    }
}
