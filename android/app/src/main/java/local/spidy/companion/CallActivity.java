package local.spidy.companion;

import android.Manifest;
import android.app.*;
import android.content.*;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.os.*;
import android.view.*;
import android.view.inputmethod.InputMethodManager;
import android.widget.*;
import org.json.JSONArray;
import org.json.JSONObject;
import java.text.SimpleDateFormat;
import java.util.*;

/** Native UI; PhoneService owns calls independently of this screen. */
public class CallActivity extends Activity {
    private static final int BG=0xff0c100f,PANEL=0xff141b18,LINE=0xff26332d,INK=0xffedf5ef,MUTED=0xff8faaa0,ACCENT=0xff7ce8b6;
    static volatile boolean sending;
    private final Handler handler=new Handler(Looper.getMainLooper());
    private PhoneStore store;
    private LinearLayout root,content,nav,messageList;
    private TextView connectionBadge,phaseLabel,durationLabel,liveTranscript;
    private ScrollView chatScroll;
    private EditText composer;
    private SpidyFace face;
    private String page="Home",pendingAction="",pendingCall="",lastIncoming="",renderedSession="";
    private int renderedMessages=-1;
    private boolean callPageActive;
    private String callPageIncoming="";
    private AlertDialog incomingDialog;
    private final BroadcastReceiver receiver=new BroadcastReceiver(){@Override public void onReceive(Context c,Intent i){refresh();}};
    private final Runnable tick=new Runnable(){@Override public void run(){updateCall();handler.postDelayed(this,1000);}};
    private int dp(float v){return (int)(v*getResources().getDisplayMetrics().density+.5f);}
    private GradientDrawable shape(int color,int radius,int stroke){GradientDrawable d=new GradientDrawable();d.setColor(color);d.setCornerRadius(dp(radius));if(stroke!=0)d.setStroke(dp(1),stroke);return d;}
    private TextView text(String value,int size,int color){TextView t=new TextView(this);t.setText(value);t.setTextSize(size);t.setTextColor(color);t.setFontFeatureSettings("kern");return t;}
    private TextView caps(String value){TextView t=text(value,10,MUTED);t.setLetterSpacing(.18f);t.setTypeface(null,Typeface.BOLD);return t;}
    private LinearLayout column(){LinearLayout l=new LinearLayout(this);l.setOrientation(LinearLayout.VERTICAL);return l;}
    private LinearLayout row(){LinearLayout l=new LinearLayout(this);l.setGravity(Gravity.CENTER_VERTICAL);return l;}
    private LinearLayout.LayoutParams lp(int w,int h){return new LinearLayout.LayoutParams(w<0?w:dp(w),h<0?h:dp(h));}
    private void gap(LinearLayout l,int size){l.addView(new View(this),lp(1,size));}
    private TextView action(String title,boolean primary,Runnable click){TextView b=text(title,14,primary?BG:INK);b.setGravity(Gravity.CENTER);b.setTypeface(null,Typeface.BOLD);b.setPadding(dp(16),dp(12),dp(16),dp(12));b.setBackground(shape(primary?ACCENT:PANEL,16,primary?0:LINE));b.setContentDescription(title);b.setOnClickListener(v->click.run());return b;}
    private void heading(LinearLayout l,String eyebrow,String title,String description){l.addView(caps(eyebrow));gap(l,10);TextView h=text(title,26,INK);h.setTypeface(Typeface.create("sans-serif-medium",Typeface.NORMAL));h.setLineSpacing(dp(1),1);l.addView(h);gap(l,8);TextView d=text(description,14,MUTED);d.setLineSpacing(dp(4),1);l.addView(d);}
    @Override public void onCreate(Bundle state){
        super.onCreate(state);store=new PhoneStore(this);getWindow().setStatusBarColor(BG);getWindow().setNavigationBarColor(BG);getWindow().setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE);
        if(state!=null)page=state.getString("page","Home");buildShell();
        if(PhoneApi.validAddress(store.address())&&!getIntent().hasExtra("incoming_call")&&!getIntent().hasExtra("answer_call"))permissions("connect","");
        handleIntent(getIntent());handler.post(tick);
    }
    @Override protected void onSaveInstanceState(Bundle state){state.putString("page",page);super.onSaveInstanceState(state);}
    @Override protected void onNewIntent(Intent intent){super.onNewIntent(intent);setIntent(intent);handleIntent(intent);}
    private void handleIntent(Intent intent){
        String id=intent.getStringExtra("incoming_call");
        if(id==null)id=intent.getStringExtra("answer_call"); // Old notifications also open the screen without answering.
        intent.removeExtra("incoming_call");intent.removeExtra("answer_call");
        if(id!=null&&!id.isEmpty()){silenceIncoming();showPage("Calls");refresh();}
        else if(Intent.ACTION_MAIN.equals(intent.getAction()))showPage("Home");
    }
    private void silenceIncoming(){if(!PhoneService.incoming.isEmpty()&&PhoneService.instance!=null)PhoneService.instance.silenceIncomingRingtone();}
    @Override public boolean dispatchTouchEvent(MotionEvent event){
        if(event.getAction()==MotionEvent.ACTION_DOWN)silenceIncoming();
        return super.dispatchTouchEvent(event);
    }
    @Override public boolean onKeyDown(int keyCode,KeyEvent event){
        if(!PhoneService.incoming.isEmpty()){
            silenceIncoming();
            if(keyCode==KeyEvent.KEYCODE_VOLUME_UP||keyCode==KeyEvent.KEYCODE_VOLUME_DOWN||keyCode==KeyEvent.KEYCODE_VOLUME_MUTE)return true;
        }
        return super.onKeyDown(keyCode,event);
    }
    @Override protected void onStart(){
        super.onStart();
        // The signature permission protects broadcasts on API 26–32, where
        // RECEIVER_NOT_EXPORTED is an inlined flag that the OS does not enforce.
        registerReceiver(receiver,new IntentFilter(PhoneService.UPDATE),getPackageName()+".INTERNAL",handler,Context.RECEIVER_NOT_EXPORTED);
        refresh();
    }
    @Override protected void onStop(){unregisterReceiver(receiver);super.onStop();}
    @Override protected void onDestroy(){handler.removeCallbacksAndMessages(null);super.onDestroy();}
    private void buildShell(){
        root=column();root.setBackgroundColor(BG);root.setPadding(dp(20),dp(12),dp(20),dp(8));
        LinearLayout toolbar=row();TextView menu=text("☰",23,INK);menu.setGravity(Gravity.CENTER);menu.setContentDescription("Open menu");menu.setOnClickListener(v->showMenu());toolbar.addView(menu,lp(42,48));
        LinearLayout brand=column();TextView name=text("S P I D Y",16,INK);name.setTypeface(null,Typeface.BOLD);brand.addView(name);gap(brand,3);brand.addView(caps("PHONE COMPANION"));toolbar.addView(brand,new LinearLayout.LayoutParams(0,-2,1));
        connectionBadge=text("● Offline",11,MUTED);connectionBadge.setPadding(dp(10),dp(7),dp(10),dp(7));connectionBadge.setBackground(shape(PANEL,20,LINE));connectionBadge.setOnClickListener(v->showPage("Connection"));toolbar.addView(connectionBadge);root.addView(toolbar);
        gap(root,15);View line=new View(this);line.setBackgroundColor(LINE);root.addView(line,lp(-1,1));
        content=column();root.addView(content,new LinearLayout.LayoutParams(-1,0,1));
        nav=row();nav.setPadding(dp(4),dp(7),dp(4),dp(7));nav.setBackground(shape(PANEL,22,LINE));root.addView(nav,lp(-1,60));setContentView(root);showPage(page);
    }
    private void showPage(String value){
        page=value;content.removeAllViews();face=null;phaseLabel=null;durationLabel=null;liveTranscript=null;messageList=null;composer=null;chatScroll=null;
        if(value.equals("Home"))buildHome();else if(value.equals("Controls"))buildControls();else if(value.equals("Chat"))buildChat();else if(value.equals("Calls"))buildCalls();else buildConnection();
        nav.removeAllViews();for(String item:new String[]{"Home","Chat","Calls","Controls"}){
            TextView tab=text(item,13,item.equals(page)?BG:MUTED);tab.setGravity(Gravity.CENTER);tab.setTypeface(null,Typeface.BOLD);tab.setBackground(shape(item.equals(page)?ACCENT:Color.TRANSPARENT,16,0));tab.setOnClickListener(v->showPage(item));
            LinearLayout.LayoutParams p=new LinearLayout.LayoutParams(0,-1,1);p.setMargins(dp(3),0,dp(3),0);nav.addView(tab,p);
        }updateCall();
    }
    private LinearLayout scrollBody(){ScrollView scroll=new ScrollView(this);LinearLayout body=column();body.setPadding(0,dp(22),0,dp(24));scroll.addView(body);content.addView(scroll,new LinearLayout.LayoutParams(-1,-1));return body;}
    private LinearLayout card(LinearLayout body){LinearLayout box=column();box.setPadding(dp(17),dp(17),dp(17),dp(17));box.setBackground(shape(PANEL,20,LINE));LinearLayout.LayoutParams p=lp(-1,-2);p.bottomMargin=dp(12);body.addView(box,p);return box;}
    private void cloudRequest(String path,JSONObject data,java.util.function.Consumer<JSONObject> done){
        if(!PhoneApi.isCloud(store.address())){toast("Connect to Spidy Cloud in Connection to use this control.");return;}
        new Thread(()->{try{JSONObject result=PhoneApi.json(store,path,data);runOnUiThread(()->{if(!isFinishing()&&!isDestroyed())done.accept(result);});}catch(Exception ex){runOnUiThread(()->{if(!isFinishing())toast(ex.getMessage()==null?"Could not reach Spidy Cloud.":ex.getMessage());});}},"spidy-controls").start();
    }
    private String indiaTime(long ms){SimpleDateFormat f=new SimpleDateFormat("EEE, d MMM · h:mm a 'IST'",Locale.ENGLISH);f.setTimeZone(TimeZone.getTimeZone("Asia/Kolkata"));return f.format(new Date(ms));}
    private String eventTime(JSONObject start){String date=start.optString("dateTime");try{return indiaTime(java.time.OffsetDateTime.parse(date).toInstant().toEpochMilli());}catch(Exception ignored){return start.optString("date",date)+" · All day";}}
    private EditText input(String hint,String value){EditText edit=new EditText(this);edit.setTextColor(INK);edit.setHintTextColor(MUTED);edit.setTextSize(15);edit.setHint(hint);edit.setText(value);edit.setPadding(dp(12),dp(10),dp(12),dp(10));edit.setBackground(shape(BG,12,LINE));return edit;}
    private void buildHome(){
        LinearLayout body=scrollBody();heading(body,"YOUR COMPANION","Welcome back.","Conversations, calendar and reminders in one place.");gap(body,12);SpidyFace hero=new SpidyFace(this);body.addView(hero,lp(-1,125));
        LinearLayout buttons=row();addEqual(buttons,action("Talk to Spidy",true,()->permissions("call","")));addEqual(buttons,action("Open chat",false,()->showPage("Chat")));body.addView(buttons,lp(-1,52));gap(body,20);
        LinearLayout status=card(body);status.addView(caps("CONNECTION"));gap(status,8);status.addView(text(PhoneApi.isCloud(store.address())?"Spidy Cloud · available with laptop off":"Private laptop connection",16,INK));gap(status,6);status.addView(text(PhoneService.connectionState,13,MUTED));gap(status,8);status.addView(action("Connection settings",false,()->showPage("Connection")),lp(-1,46));
        LinearLayout feed=column();body.addView(feed);if(!PhoneApi.isCloud(store.address())){feed.addView(text("Connect to Spidy Cloud for your calendar and reminder calls.",14,MUTED));return;}feed.addView(text("Loading your day…",14,MUTED));
        cloudRequest("/v1/dashboard",new JSONObject(),data->{if(!page.equals("Home"))return;feed.removeAllViews();LinearLayout overview=card(feed);overview.addView(caps("TODAY AT A GLANCE"));gap(overview,9);overview.addView(text((data.optBoolean("google_connected")?"Google connected":"Connect Google in Controls")+"\nLaptop: "+(data.optBoolean("laptop_online")?"Online for Windows tasks":"Offline · cloud conversation available"),14,INK));if(!data.optString("warning").isEmpty())overview.addView(text(data.optString("warning"),12,0xffffb0ac));
            gap(feed,8);feed.addView(caps("UPCOMING CALENDAR"));gap(feed,10);JSONArray events=data.optJSONArray("events");if(events==null||events.length()==0)feed.addView(text("No events in the next 24 hours.",14,MUTED));else for(int i=0;i<Math.min(4,events.length());i++){JSONObject event=events.optJSONObject(i);LinearLayout box=card(feed);box.addView(text(event.optString("title"),16,INK));JSONObject start=event.optJSONObject("start");if(start!=null)box.addView(text(eventTime(start),12,MUTED));}
            gap(feed,20);feed.addView(caps("REMINDER CALLS"));gap(feed,10);JSONArray reminders=data.optJSONArray("reminders");if(reminders==null||reminders.length()==0)feed.addView(text("No reminder calls yet. Set a time and Spidy will call you.",14,MUTED));else for(int i=0;i<Math.min(4,reminders.length());i++){JSONObject r=reminders.optJSONObject(i);LinearLayout box=card(feed);box.addView(text(r.optString("title"),16,INK));box.addView(text(indiaTime(r.optLong("due")*1000)+" · "+r.optString("repeat"),12,MUTED));}
            gap(feed,12);feed.addView(action("Schedule a call",true,this::reminderEditor),lp(-1,50));gap(feed,10);feed.addView(action("Manage controls",false,()->showPage("Controls")),lp(-1,48));
        });
    }
    private void buildControls(){
        LinearLayout body=scrollBody();heading(body,"MAKE SPIDY YOURS","Controls","Choose who Spidy reads mail from and when he calls you.");gap(body,22);LinearLayout voice=card(body);voice.addView(caps("SPIDY'S VOICE"));gap(voice,10);voice.addView(text(CloudSpeech.voiceDescription(this),15,INK));gap(voice,9);voice.addView(action("Choose call voice",false,this::chooseVoice),lp(-1,46));gap(voice,8);voice.addView(text("Install the original-voice APK once to hear the earlier Piper phone voice, even with the laptop off.",12,MUTED));
        LinearLayout account=card(body);account.addView(action("Google account & alert calls",false,()->startActivity(new Intent(this,GoogleActivity.class))),lp(-1,48));gap(account,8);account.addView(action("Connection settings",false,()->showPage("Connection")),lp(-1,46));
        if(!PhoneApi.isCloud(store.address())){body.addView(text("Connect to Spidy Cloud for sender permissions and scheduled calls.",14,MUTED));return;}
        LinearLayout allowed=card(body);allowed.addView(caps("ALLOWED EMAIL SENDERS"));gap(allowed,8);allowed.addView(text("Automatic email alerts use only these senders. You can ask Spidy directly about other emails without adding them here.",13,MUTED));gap(allowed,12);EditText addresses=input("teacher@example.com\nfriend@example.com","");addresses.setMinLines(3);addresses.setMaxLines(7);addresses.setInputType(android.text.InputType.TYPE_CLASS_TEXT|android.text.InputType.TYPE_TEXT_FLAG_MULTI_LINE|android.text.InputType.TYPE_TEXT_VARIATION_EMAIL_ADDRESS);allowed.addView(addresses,lp(-1,-2));gap(allowed,10);
        allowed.addView(action("Save allowed senders",true,()->{String[] values=addresses.getText().toString().split("[,;\\s]+");JSONArray list=new JSONArray();for(String value:values)if(!value.trim().isEmpty())list.put(value.trim());try{cloudRequest("/v1/preferences/save",new JSONObject().put("allowed_senders",list),r->toast("Allowed senders saved. Old mail will not trigger alerts."));}catch(Exception ignored){}}),lp(-1,48));
        cloudRequest("/v1/preferences",new JSONObject(),data->{JSONArray values=data.optJSONArray("allowed_senders");if(values!=null){StringBuilder lines=new StringBuilder();for(int i=0;i<values.length();i++){if(i>0)lines.append('\n');lines.append(values.optString(i));}addresses.setText(lines.toString());}});
        gap(body,12);body.addView(caps("SCHEDULED REMINDER CALLS"));gap(body,10);body.addView(action("+ Schedule a call",true,this::reminderEditor),lp(-1,50));gap(body,12);LinearLayout list=column();body.addView(list);
        cloudRequest("/v1/reminders/list",new JSONObject(),data->{JSONArray reminders=data.optJSONArray("reminders");if(reminders==null||reminders.length()==0){list.addView(text("No scheduled calls. Times use India Standard Time.",13,MUTED));return;}for(int i=0;i<reminders.length();i++){JSONObject r=reminders.optJSONObject(i);LinearLayout box=card(list);box.addView(text(r.optString("title"),16,INK));gap(box,6);box.addView(text(indiaTime(r.optLong("due")*1000)+" · "+r.optString("repeat"),13,MUTED));gap(box,10);box.addView(action("Cancel reminder",false,()->new AlertDialog.Builder(this).setTitle("Cancel this reminder?").setMessage(r.optString("title")).setNegativeButton("Keep",null).setPositiveButton("Cancel reminder",(d,w)->{try{cloudRequest("/v1/reminders/cancel",new JSONObject().put("id",r.optString("id")),result->showPage("Controls"));}catch(Exception ignored){}}).show()),lp(-1,44));}});
        gap(body,16);body.addView(text("Calls are checked each minute and may arrive about a minute late, plus network delay. Keep the phone online with Spidy's background connection running. A powered-off or force-stopped phone cannot receive calls.",12,MUTED));
    }
    private void reminderEditor(){
        if(!PhoneApi.isCloud(store.address())){toast("Connect to Spidy Cloud first.");return;}LinearLayout body=column();body.setPadding(dp(20),dp(12),dp(20),dp(12));EditText title=input("What should Spidy remind you about?","");body.addView(title,lp(-1,-2));gap(body,14);
        Calendar when=Calendar.getInstance(TimeZone.getTimeZone("Asia/Kolkata"));when.add(Calendar.MINUTE,5);when.set(Calendar.SECOND,0);when.set(Calendar.MILLISECOND,0);TextView date=action(indiaTime(when.getTimeInMillis()),false,()->{});body.addView(date,lp(-1,-2));date.setOnClickListener(v->new DatePickerDialog(this,(picker,y,m,d)->{when.set(y,m,d);new TimePickerDialog(this,(clock,h,min)->{when.set(Calendar.HOUR_OF_DAY,h);when.set(Calendar.MINUTE,min);date.setText(indiaTime(when.getTimeInMillis()));},when.get(Calendar.HOUR_OF_DAY),when.get(Calendar.MINUTE),false).show();},when.get(Calendar.YEAR),when.get(Calendar.MONTH),when.get(Calendar.DAY_OF_MONTH)).show());gap(body,12);
        body.addView(text("Repeat",14,MUTED));Spinner repeat=new Spinner(this);ArrayAdapter<String> adapter=new ArrayAdapter<>(this,android.R.layout.simple_spinner_dropdown_item,new String[]{"Once","Daily","Weekly"});repeat.setAdapter(adapter);body.addView(repeat,lp(-1,48));CheckBox calendar=new CheckBox(this);calendar.setText("Read upcoming Calendar events");calendar.setTextColor(INK);calendar.setChecked(true);body.addView(calendar);CheckBox mail=new CheckBox(this);mail.setText("Read recent allowed mail");mail.setTextColor(INK);body.addView(mail);gap(body,8);body.addView(text("All times are IST. This schedules a Spidy call; it does not create a Google Calendar event.",12,MUTED));
        ScrollView scroll=new ScrollView(this);scroll.addView(body);AlertDialog dialog=new AlertDialog.Builder(this).setTitle("Schedule a reminder call").setView(scroll).setNegativeButton("Cancel",null).setPositiveButton("Schedule",null).create();dialog.setOnShowListener(v->dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener(button->{if(title.getText().toString().trim().isEmpty()){title.setError("Enter a reminder title");return;}if(when.getTimeInMillis()<=System.currentTimeMillis()){toast("Choose a future time.");return;}
            try{JSONObject data=new JSONObject().put("title",title.getText().toString().trim()).put("due",when.getTimeInMillis()/1000).put("repeat",new String[]{"once","daily","weekly"}[repeat.getSelectedItemPosition()]).put("include_calendar",calendar.isChecked()).put("include_mail",mail.isChecked());dialog.getButton(AlertDialog.BUTTON_POSITIVE).setEnabled(false);cloudRequest("/v1/reminders/add",data,r->{dialog.dismiss();toast("Reminder call scheduled");showPage("Home");});handler.postDelayed(()->{if(dialog.isShowing())dialog.getButton(AlertDialog.BUTTON_POSITIVE).setEnabled(true);},3000);}catch(Exception ex){toast(ex.getMessage());}}));dialog.show();
    }
    private void chooseVoice(){
        if(PhoneService.inCall){toast("Finish the call before changing voice.");return;}new AlertDialog.Builder(this).setTitle("Call voice").setItems(new String[]{"Original Spidy phone voice · Piper","Android system voice"},(d,index)->{if(index==0&&!CloudSpeech.piperInstalled(this)){new AlertDialog.Builder(this).setTitle("Install original voice").setMessage("Install spidy-original-piper-voice.apk from your Tailscale received files. It contains the earlier Lessac High Piper voice and runs offline. Then choose Piper here.").setPositiveButton("OK",null).show();return;}getSharedPreferences("CallActivity",MODE_PRIVATE).edit().putString("voice_engine",index==0?CloudSpeech.PIPER_ENGINE:"").apply();if(PhoneService.instance!=null)PhoneService.instance.reloadCloudVoice();showPage("Controls");toast("Call voice updated");}).setNegativeButton("Cancel",null).show();
    }

    private void buildChat(){
        LinearLayout top=row();top.setPadding(0,dp(20),0,dp(15));LinearLayout title=column();title.addView(caps("YOUR CONVERSATION"));gap(title,5);TextView h=text("Talk to Spidy",24,INK);h.setTypeface(null,Typeface.BOLD);title.addView(h);top.addView(title,new LinearLayout.LayoutParams(0,-2,1));top.addView(action("Voice call",false,()->permissions("call","")));content.addView(top);
        chatScroll=new ScrollView(this);chatScroll.setFillViewport(true);chatScroll.setVerticalScrollBarEnabled(false);messageList=column();chatScroll.addView(messageList,new ScrollView.LayoutParams(-1,-2));content.addView(chatScroll,new LinearLayout.LayoutParams(-1,0,1));
        LinearLayout compose=row();compose.setPadding(dp(7),dp(6),dp(6),dp(6));compose.setBackground(shape(PANEL,22,LINE));
        composer=new EditText(this);composer.setHint("Message Spidy…");composer.setTextColor(INK);composer.setHintTextColor(MUTED);composer.setTextSize(14);composer.setMaxLines(4);composer.setMinLines(1);composer.setBackgroundColor(Color.TRANSPARENT);composer.setPadding(dp(10),dp(7),dp(6),dp(7));composer.setInputType(android.text.InputType.TYPE_CLASS_TEXT|android.text.InputType.TYPE_TEXT_FLAG_MULTI_LINE|android.text.InputType.TYPE_TEXT_FLAG_CAP_SENTENCES);composer.setContentDescription("Message Spidy");compose.addView(composer,new LinearLayout.LayoutParams(0,-2,1));
        TextView send=action("↑",true,()->sendMessage());send.setContentDescription("Send message");compose.addView(send,lp(46,44));LinearLayout.LayoutParams cp=lp(-1,-2);cp.setMargins(0,dp(10),0,dp(9));content.addView(compose,cp);
        TextView note=text("Cloud conversation · Windows tasks need your laptop",10,MUTED);note.setGravity(Gravity.CENTER);content.addView(note,lp(-1,22));renderedMessages=-1;renderChat();
    }
    private void renderChat(){
        if(messageList==null)return;JSONArray all=store.messages();String session=store.session();
        if(renderedMessages==all.length()&&session.equals(renderedSession))return;renderedMessages=all.length();renderedSession=session;messageList.removeAllViews();int count=0;
        for(int i=0;i<all.length();i++){JSONObject m=all.optJSONObject(i);if(m==null||!session.equals(m.optString("session")))continue;count++;bubble(m);}
        if(count==0){
            LinearLayout welcome=column();welcome.setPadding(dp(5),dp(8),dp(5),dp(16));SpidyFace hero=new SpidyFace(this);welcome.addView(hero,lp(-1,145));
            heading(welcome,"YOUR DESKTOP, WITH YOU","What’s on your mind?","Message your companion or start a voice call. Your conversations stay right here.");gap(welcome,18);
            for(String suggestion:new String[]{"Hey Spidy, how are you?","Build a personal portfolio website","Fix a bug in my code"}){
                TextView chip=action(suggestion+"  ↗",false,()->{composer.setText(suggestion);composer.setSelection(suggestion.length());});LinearLayout.LayoutParams p=lp(-1,-2);p.bottomMargin=dp(8);welcome.addView(chip,p);
            }messageList.addView(welcome);
        }
        if(count>0)chatScroll.post(()->chatScroll.fullScroll(View.FOCUS_DOWN));
    }
    private void bubble(JSONObject m){
        boolean user=m.optString("role").equals("user"),system=m.optString("role").equals("system");
        LinearLayout wrap=column();wrap.setGravity(user?Gravity.RIGHT:Gravity.LEFT);LinearLayout box=column();box.setPadding(dp(15),dp(12),dp(15),dp(11));box.setBackground(shape(user?0xff203d30:PANEL,18,user?0xff355b47:LINE));
        TextView who=caps(user?"YOU":system?"CONNECTION":"SPIDY");who.setTextColor(user?ACCENT:MUTED);box.addView(who,lp(-1,-2));gap(box,6);
        String value=m.optString("text");TextView body=text(value,16,INK);body.setLineSpacing(dp(4),1);body.setTextIsSelectable(true);box.addView(body,lp(-1,-2));gap(box,7);box.addView(text(time(m.optLong("time"),"h:mm a"),11,MUTED),lp(-1,-2));
        // WRAP_CONTENT + MATCH_PARENT children inside a ScrollView can measure
        // to only the bubble padding. Resolve the message width in pixels first.
        int available=messageList.getWidth()>0?messageList.getWidth():getResources().getDisplayMetrics().widthPixels-root.getPaddingLeft()-root.getPaddingRight();
        int bubbleWidth=Math.min(dp(520),Math.max(dp(140),(int)(available*.88f)));
        wrap.addView(box,new LinearLayout.LayoutParams(bubbleWidth,LinearLayout.LayoutParams.WRAP_CONTENT));LinearLayout.LayoutParams p=lp(-1,-2);p.bottomMargin=dp(13);messageList.addView(wrap,p);
    }
    private void sendMessage(){
        String value=composer.getText().toString().trim();if(value.isEmpty())return;if(value.length()>4000){toast("Keep messages under 4,000 characters.");return;}
        if(sending){toast("Spidy is finishing your previous message.");return;}
        if(PhoneService.inCall){toast("Finish the voice call before sending a typed message.");return;}
        if(PhoneService.instance==null){toast("Connect your laptop in Connection first.");showPage("Connection");return;}
        sending=true;String session=store.session();store.add("user",value,session);composer.setText("");renderChat();PhoneService.instance.sendMessage(value,session);connectionBadge.setText("● Thinking");
    }
    private void buildCalls(){
        callPageIncoming=PhoneService.incoming;
        if(!PhoneService.inCall&&!callPageIncoming.isEmpty()){buildIncomingCall(callPageIncoming);return;}
        callPageActive=PhoneService.inCall;ScrollView scroll=new ScrollView(this);scroll.setVerticalScrollBarEnabled(false);LinearLayout body=column();body.setPadding(0,dp(24),0,dp(20));scroll.addView(body);content.addView(scroll,new LinearLayout.LayoutParams(-1,-1));
        body.addView(caps("A FAMILIAR VOICE, ANYWHERE"));gap(body,10);TextView title=text("Spidy is here.",30,INK);title.setTypeface(null,Typeface.BOLD);body.addView(title);
        face=new SpidyFace(this);body.addView(face,lp(-1,255));phaseLabel=text("Ready when you are",20,INK);phaseLabel.setGravity(Gravity.CENTER);body.addView(phaseLabel);
        durationLabel=text("Your private conversation with Spidy",12,MUTED);durationLabel.setGravity(Gravity.CENTER);LinearLayout.LayoutParams dlp=lp(-1,-2);dlp.topMargin=dp(8);body.addView(durationLabel,dlp);gap(body,22);
        LinearLayout buttons=row();
        if(PhoneService.inCall){
            addEqual(buttons,action(PhoneService.muted?"Unmute":"Mute",false,()->{if(PhoneService.instance!=null)PhoneService.instance.toggleMute();showPage("Calls");}));
            addEqual(buttons,action(PhoneService.speaker?"Earpiece":"Speaker",false,()->{if(PhoneService.instance!=null)PhoneService.instance.toggleSpeaker();showPage("Calls");}));
            TextView end=action("End call",false,()->{if(PhoneService.instance!=null)PhoneService.instance.finishCall(true,"Call ended");showPage("Calls");});end.setTextColor(0xffffa4a4);end.setBackground(shape(0xff3d2023,16,0xff583036));addEqual(buttons,end);
        }else addEqual(buttons,action("Start voice call",true,()->permissions("call","")));
        body.addView(buttons,lp(-1,54));gap(body,25);
        if(PhoneService.inCall){body.addView(caps("LIVE TRANSCRIPT"));gap(body,12);liveTranscript=text("Connecting Spidy's voice…",13,MUTED);liveTranscript.setLineSpacing(dp(4),1);body.addView(liveTranscript);}
        else{body.addView(caps("RECENT CALLS"));gap(body,12);JSONArray calls=store.calls();
            if(calls.length()==0)body.addView(text("Your calls will appear here.\nStart a conversation whenever you're ready.",14,MUTED));
            for(int i=calls.length()-1;i>=Math.max(0,calls.length()-8);i--){JSONObject c=calls.optJSONObject(i);LinearLayout card=column();card.setPadding(dp(15),dp(13),dp(15),dp(13));card.setBackground(shape(PANEL,16,LINE));card.addView(text(c.optString("detail"),15,INK));gap(card,5);card.addView(text(time(c.optLong("time"),"MMM d · h:mm a")+"    "+duration(c.optLong("duration")),12,MUTED));LinearLayout.LayoutParams p=lp(-1,-2);p.bottomMargin=dp(8);body.addView(card,p);}
        }
    }
    private void buildIncomingCall(String id){
        callPageActive=false;LinearLayout panel=column();panel.setGravity(Gravity.CENTER);panel.setPadding(dp(8),dp(26),dp(8),dp(28));
        panel.addView(caps("INCOMING VOICE CALL"));gap(panel,18);TextView title=text("Spidy",36,INK);title.setTypeface(null,Typeface.BOLD);panel.addView(title);
        SpidyFace avatar=new SpidyFace(this);panel.addView(avatar,lp(-1,245));
        TextView hint=text("Your desktop companion is calling",15,MUTED);hint.setGravity(Gravity.CENTER);panel.addView(hint);gap(panel,10);
        TextView privacy=text("Tap Answer to connect. Press a volume button to silence the ringtone.",12,MUTED);privacy.setGravity(Gravity.CENTER);panel.addView(privacy);gap(panel,35);
        LinearLayout choices=row();TextView decline=action("Decline",false,()->{if(PhoneService.instance!=null)PhoneService.instance.decline(id);});decline.setTextColor(0xffffaaaa);decline.setBackground(shape(0xff352023,18,0xff573037));addEqual(choices,decline);
        addEqual(choices,action("Answer",true,()->permissions("answer",id)));panel.addView(choices,lp(-1,60));
        ScrollView scroll=new ScrollView(this);scroll.setFillViewport(true);scroll.addView(panel);content.addView(scroll,new LinearLayout.LayoutParams(-1,-1));
    }
    private void addEqual(LinearLayout row,View v){LinearLayout.LayoutParams p=new LinearLayout.LayoutParams(0,-1,1);p.setMargins(0,0,dp(6),0);row.addView(v,p);}
    private void buildConnection(){
        ScrollView scroll=new ScrollView(this);LinearLayout body=column();body.setPadding(0,dp(25),0,dp(20));scroll.addView(body);content.addView(scroll,new LinearLayout.LayoutParams(-1,-1));
        heading(body,"YOUR PRIVATE CONNECTION","One companion.\nTwo devices.","Private mode uses Tailscale and your laptop. Cloud mode keeps Spidy available when the laptop is off.");gap(body,24);
        LinearLayout card=column();card.setPadding(dp(18),dp(18),dp(18),dp(18));card.setBackground(shape(PANEL,20,LINE));card.addView(caps("SPIDY ADDRESS"));gap(card,9);
        EditText address=new EditText(this);address.setTextColor(INK);address.setTextSize(14);address.setSingleLine(true);address.setHint("Private address or HTTPS cloud URL");address.setHintTextColor(MUTED);address.setText(store.address());address.setPadding(dp(12),dp(12),dp(12),dp(12));address.setBackground(shape(BG,12,LINE));address.setInputType(android.text.InputType.TYPE_CLASS_TEXT|android.text.InputType.TYPE_TEXT_VARIATION_URI);card.addView(address,lp(-1,50));gap(card,12);
        card.addView(action(PhoneService.instance==null?"Connect Spidy":"Reconnect Spidy",true,()->{
            String value=address.getText().toString().trim().replaceAll("/+$","");if(!PhoneApi.validAddress(value)){toast("Use your private Tailscale address or your own HTTPS workers.dev cloud address.");return;}
            if(PhoneService.inCall){toast("End the current call before reconnecting.");return;}if(PhoneService.instance!=null)stopService(new Intent(this,PhoneService.class));store.address(value);permissions("connect","");((InputMethodManager)getSystemService(INPUT_METHOD_SERVICE)).hideSoftInputFromWindow(address.getWindowToken(),0);toast("Connecting to Spidy…");
        }),lp(-1,50));gap(card,16);card.addView(caps("PAIRING KEY"));gap(card,7);
        TextView key=text(store.key(),14,INK);key.setTypeface(Typeface.MONOSPACE);key.setTextIsSelectable(true);card.addView(key);gap(card,9);card.addView(action("Copy pairing key",false,()->{((android.content.ClipboardManager)getSystemService(CLIPBOARD_SERVICE)).setPrimaryClip(ClipData.newPlainText("Spidy pairing key",store.key()));toast("Pairing key copied");}),lp(-1,44));body.addView(card);gap(body,20);
        body.addView(text("On your laptop, choose Call my phone and enter this pairing key. This connects your phone to your own Spidy.",13,MUTED));gap(body,18);
        body.addView(action("Background & notifications",false,()->startActivity(new Intent(android.provider.Settings.ACTION_APP_NOTIFICATION_SETTINGS).putExtra(android.provider.Settings.EXTRA_APP_PACKAGE,getPackageName()))),lp(-1,48));gap(body,9);
        body.addView(action("Battery settings",false,()->startActivity(new Intent(android.provider.Settings.ACTION_APPLICATION_DETAILS_SETTINGS,android.net.Uri.parse("package:"+getPackageName())))),lp(-1,48));gap(body,9);
        body.addView(text("Allow notifications for incoming calls. If your phone stops the connection, allow background battery use in Android settings. Force-stopping the app stops incoming calls until you reopen it.",12,MUTED));gap(body,15);
        body.addView(action("Disconnect",false,()->{service("disconnect",null);toast("Disconnected");}),lp(-1,44));gap(body,18);body.addView(text("SPIDY PHONE 0.8  ·  PRIVATE BY DESIGN\nVoice uses your laptop in private mode and Spidy Cloud in cloud mode. Message history is saved on this phone. Raw microphone recordings are not saved.",11,MUTED));
    }
    private void showMenu(){
        Dialog drawer=new Dialog(this);LinearLayout body=column();body.setPadding(dp(24),dp(36),dp(24),dp(25));body.setBackgroundColor(BG);body.addView(text("S P I D Y",24,INK));gap(body,6);body.addView(caps("YOUR DESKTOP, WITH YOU"));gap(body,28);
        for(String item:new String[]{"Dashboard","Controls & reminders","New conversation","Conversations","Voice calls","Google account","Connection & settings","Clear phone history"}){
            TextView entry=action(item,false,()->{drawer.dismiss();if(item.equals("Dashboard"))showPage("Home");else if(item.equals("Controls & reminders"))showPage("Controls");else if(item.equals("New conversation")){if(sending||PhoneService.inCall){toast("Finish your current conversation first.");return;}store.newConversation();showPage("Chat");}
                else if(item.equals("Conversations"))history();else if(item.equals("Voice calls"))showPage("Calls");else if(item.equals("Google account"))startActivity(new Intent(this,GoogleActivity.class));else if(item.equals("Connection & settings"))showPage("Connection");else new AlertDialog.Builder(this).setTitle("Clear phone history?").setMessage("This removes the messages and call history saved on this phone.").setNegativeButton("Cancel",null).setPositiveButton("Clear",(d,w)->{if(PhoneService.inCall||sending){toast("Finish the call or message first.");return;}store.clear();showPage("Chat");}).show();});body.addView(entry,lp(-1,54));gap(body,10);
        }gap(body,22);body.addView(text("Built for your own Spidy.\nConnected wherever you are.",13,MUTED));drawer.setContentView(body);Window w=drawer.getWindow();if(w!=null){w.setBackgroundDrawableResource(android.R.color.transparent);w.setGravity(Gravity.LEFT);}drawer.show();if(w!=null)w.setLayout((int)(getResources().getDisplayMetrics().widthPixels*.86),-1);
    }
    private void history(){
        LinkedHashMap<String,String> sessions=new LinkedHashMap<>();JSONArray all=store.messages();for(int i=all.length()-1;i>=0;i--){JSONObject m=all.optJSONObject(i);if(m!=null&&m.optString("role").equals("user")){String id=m.optString("session");if(!sessions.containsKey(id))sessions.put(id,m.optString("text"));}}
        if(sessions.isEmpty()){toast("Your saved conversations will appear here.");return;}
        String[] ids=sessions.keySet().toArray(new String[0]),titles=new String[ids.length];for(int i=0;i<ids.length;i++){String title=sessions.get(ids[i]);titles[i]=title.length()>55?title.substring(0,55)+"…":title;}
        new AlertDialog.Builder(this).setTitle("Conversations").setItems(titles,(d,i)->{if(PhoneService.inCall||sending){toast("Finish the current call or message first.");return;}store.select(ids[i]);showPage("Chat");}).setNegativeButton("Close",null).show();
    }
    private void permissions(String action,String call){
        if(!action.equals("connect")&&!PhoneApi.validAddress(store.address())){showPage("Connection");toast("Connect your laptop first.");return;}
        if(!action.equals("connect")&&PhoneService.inCall){showPage("Calls");return;}
        pendingAction=action;pendingCall=call;ArrayList<String> required=new ArrayList<>();
        if(!action.equals("connect")&&checkSelfPermission(Manifest.permission.RECORD_AUDIO)!=PackageManager.PERMISSION_GRANTED)required.add(Manifest.permission.RECORD_AUDIO);
        if(Build.VERSION.SDK_INT>=33&&checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS)!=PackageManager.PERMISSION_GRANTED)required.add(Manifest.permission.POST_NOTIFICATIONS);
        if(required.isEmpty())continueAction();else requestPermissions(required.toArray(new String[0]),41);
    }
    @Override public void onRequestPermissionsResult(int r,String[] p,int[] g){super.onRequestPermissionsResult(r,p,g);if(r==41){if(!pendingAction.equals("connect")&&checkSelfPermission(Manifest.permission.RECORD_AUDIO)!=PackageManager.PERMISSION_GRANTED){toast("Microphone permission is needed for a call.");return;}continueAction();}}
    private void continueAction(){service(pendingAction,pendingCall);if(!pendingAction.equals("connect"))showPage("Calls");pendingAction="";pendingCall="";}
    private void service(String action,String call){Intent i=new Intent(this,PhoneService.class).setAction(action);if(call!=null)i.putExtra("call_id",call);if(Build.VERSION.SDK_INT>=26)startForegroundService(i);else startService(i);}
    private void refresh(){
        connectionBadge.setText(sending?"● Thinking":PhoneService.connected?"● Online":"● Offline");connectionBadge.setTextColor(PhoneService.connected?ACCENT:MUTED);connectionBadge.setContentDescription(PhoneService.connectionState);
        renderChat();if(page.equals("Calls")&&(PhoneService.inCall!=callPageActive||!PhoneService.incoming.equals(callPageIncoming)))showPage("Calls");updateCall();
        String id=PhoneService.incoming;if(!id.isEmpty()&&!id.equals(lastIncoming)&&!PhoneService.inCall){lastIncoming=id;showPage("Calls");}
    }
    private void updateCall(){
        if(phaseLabel==null)return;String phase=PhoneService.phase;String label="Ready when you are";
        if(PhoneService.inCall)label=phase.equals("speaking")?"Spidy is speaking":phase.equals("thinking")?"Thinking it through…":phase.equals("muted")?"Microphone muted":phase.equals("connecting")?"Connecting Spidy's voice…":phase.equals("hearing")?"I'm listening…":phase.equals("retrying")?PhoneService.connectionState:"Listening to you";
        else if(phase.equals("connecting"))label="Connecting to Spidy…";
        phaseLabel.setText(label);if(face!=null)face.state(phase);
        durationLabel.setText(PhoneService.inCall?duration((SystemClock.elapsedRealtime()-PhoneService.callStarted)/1000)+"  ·  "+(PhoneService.speaker?"Speaker":"Earpiece"):PhoneService.connectionState);
        if(PhoneService.inCall&&!PhoneService.voiceError.isEmpty())durationLabel.setText(PhoneService.voiceError);
        if(liveTranscript!=null){JSONArray all=store.messages();String lines="";int shown=0;for(int i=all.length()-1;i>=0&&shown<2;i--){JSONObject m=all.optJSONObject(i);if(m==null||!store.session().equals(m.optString("session")))continue;lines=(m.optString("role").equals("user")?"You: ":"Spidy: ")+m.optString("text")+"\n\n"+lines;shown++;}liveTranscript.setText(lines.isEmpty()?"Your conversation will appear here.":lines.trim());}
    }
    private String time(long ms,String pattern){return new SimpleDateFormat(pattern,Locale.getDefault()).format(new Date(ms));}
    private static String duration(long sec){return String.format(Locale.ROOT,"%02d:%02d",sec/60,sec%60);}
    private void toast(String value){Toast.makeText(this,value,Toast.LENGTH_LONG).show();}
}
