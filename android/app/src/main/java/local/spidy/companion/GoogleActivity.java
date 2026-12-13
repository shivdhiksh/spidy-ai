package local.spidy.companion;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.graphics.Color;
import android.net.Uri;
import android.os.Bundle;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.TextView;
import org.json.JSONObject;

/** Google consent opens in the system browser; credentials never go into this APK. */
public class GoogleActivity extends Activity {
    private PhoneStore store;
    private TextView status;
    private void action(LinearLayout root,String title,Runnable task){Button b=new Button(this);b.setText(title);b.setOnClickListener(v->task.run());root.addView(b);}
    @Override public void onCreate(Bundle saved){
        super.onCreate(saved);store=new PhoneStore(this);
        LinearLayout root=new LinearLayout(this);root.setOrientation(LinearLayout.VERTICAL);root.setPadding(40,65,40,35);root.setBackgroundColor(Color.rgb(16,11,14));
        TextView title=new TextView(this);title.setText("Google account");title.setTextSize(28);title.setTextColor(Color.WHITE);root.addView(title);
        status=new TextView(this);status.setTextSize(16);status.setTextColor(0xffd0bcc4);status.setPadding(0,30,0,40);root.addView(status);
        action(root,"Connect Gmail & Calendar",()->request("/v1/google/link",new JSONObject(),result->{
            String link=result.optString("url");Uri uri=Uri.parse(link);
            if(!"https".equals(uri.getScheme())||!"accounts.google.com".equals(uri.getHost()))throw new Exception("Invalid Google consent link.");
            runOnUiThread(()->startActivity(new Intent(Intent.ACTION_VIEW,uri)));
        }));
        action(root,"Enable mail & calendar calls",()->alerts(true));
        action(root,"Pause automatic calls",()->alerts(false));
        action(root,"Refresh status",this::refresh);
        action(root,"Disconnect Google",()->new AlertDialog.Builder(this).setTitle("Disconnect Google?").setMessage("This stops Google checks and removes Spidy's saved cloud token. Your mail and calendar events stay unchanged.").setNegativeButton("Cancel",null).setPositiveButton("Disconnect",(d,w)->request("/v1/google/disconnect",new JSONObject(),r->runOnUiThread(this::refresh))).show());
        TextView note=new TextView(this);note.setText("Read-only Gmail and primary-calendar access. Google passwords are never requested by Spidy. Mail, calendar data and speech used for answers are processed in your Cloudflare account. Automatic checks run about every 10 minutes. The first inbox check establishes a baseline; old mail does not trigger calls. Full conversation uses Spidy Cloud's daily free AI allowance. Your laptop must be on for Windows tasks.");note.setTextColor(0xffad98a2);note.setTextSize(13);note.setPadding(0,35,0,0);root.addView(note);
        android.widget.ScrollView scroll=new android.widget.ScrollView(this);scroll.addView(root);setContentView(scroll);
        refresh();
    }
    @Override protected void onResume(){super.onResume();if(status!=null)refresh();}
    private void alerts(boolean enabled){try{request("/v1/google/alerts",new JSONObject().put("enabled",enabled),r->runOnUiThread(this::refresh));}catch(Exception e){status.setText(e.getMessage());}}
    private void refresh(){
        if(!PhoneApi.isCloud(store.address())){status.setText("Set your Spidy Cloud HTTPS address in Connection first. Your current Tailscale address needs the laptop running.");return;}
        request("/v1/google/status",new JSONObject(),r->runOnUiThread(()->status.setText((r.optBoolean("connected")?"Google connected":"Google not connected")+"\nAutomatic calls: "+(r.optBoolean("alerts")?"On":"Off"))));
    }
    private interface Result{void accept(JSONObject value)throws Exception;}
    private void request(String path,JSONObject body,Result done){
        if(!PhoneApi.isCloud(store.address())){status.setText("Configure your Spidy Cloud address first.");return;}
        new Thread(()->{try{done.accept(PhoneApi.json(store,path,body));}catch(Exception e){runOnUiThread(()->status.setText(e.getMessage()==null?"Could not reach Spidy Cloud.":e.getMessage()));}},"spidy-google").start();
    }
}
