package local.spidy.companion;

import android.Manifest;
import android.app.*;
import android.content.*;
import android.content.pm.PackageManager;
import android.content.pm.ServiceInfo;
import android.media.*;
import android.media.audiofx.*;
import android.os.*;
import android.util.Base64;
import org.json.JSONObject;
import java.io.ByteArrayOutputStream;
import java.net.HttpURLConnection;
import java.nio.*;
import java.util.ArrayDeque;
import java.util.concurrent.atomic.AtomicInteger;

/** Keeps signaling alive independently of the Activity; microphone starts only after consent. */
public class PhoneService extends Service {
    static final String UPDATE="local.spidy.companion.UPDATE";
    static volatile PhoneService instance;
    static volatile String connectionState="Disconnected", phase="idle", incoming="";
    static volatile String voiceError="";
    static volatile boolean connected, inCall, muted, speaker=true;
    static volatile long callStarted;
    private PhoneStore store;
    private final Handler main=new Handler(Looper.getMainLooper());
    private final AtomicInteger pollGeneration=new AtomicInteger();
    private final AtomicInteger callGeneration=new AtomicInteger();
    private volatile boolean running;
    private volatile String callId="",callSession="";
    private volatile HttpURLConnection pollConnection,voiceConnection;
    private volatile AudioRecord recorder;
    private volatile AudioTrack track;
    private AudioManager manager;
    private AudioFocusRequest focus;
    private int oldMode;
    private boolean oldSpeaker;
    private AudioDeviceInfo oldDevice;
    private MediaPlayer ringtone;
    private CloudSpeech cloudSpeech;
    void reloadCloudVoice(){if(inCall)return;if(cloudSpeech!=null)cloudSpeech.close();cloudSpeech=new CloudSpeech(this);}

    @Override public void onCreate(){super.onCreate();instance=this;store=new PhoneStore(this);manager=(AudioManager)getSystemService(AUDIO_SERVICE);cloudSpeech=new CloudSpeech(this);
        NotificationManager nm=getSystemService(NotificationManager.class);
        nm.createNotificationChannel(new NotificationChannel("connection","Spidy connection",NotificationManager.IMPORTANCE_LOW));
        NotificationChannel calls=new NotificationChannel("incoming","Incoming Spidy calls",NotificationManager.IMPORTANCE_HIGH);
        calls.setSound(null,null); // The bundled ringtone is controlled by the call lifecycle below.
        nm.createNotificationChannel(calls);
    }
    @Override public android.os.IBinder onBind(Intent intent){return null;}
    @Override public int onStartCommand(Intent intent,int flags,int startId){
        String action=intent==null?"connect":intent.getAction();
        if("disconnect".equals(action)){finishCall(true,"Call ended");stopSelf();return START_NOT_STICKY;}
        showForeground();
        if("hangup".equals(action))finishCall(true,"Call ended");
        else if("decline".equals(action))decline(incoming);
        else if("silence".equals(action))silenceIncomingRingtone();
        else if("answer".equals(action)){if(checkSelfPermission(Manifest.permission.RECORD_AUDIO)==PackageManager.PERMISSION_GRANTED)answer(intent.getStringExtra("call_id"));}
        else if("call".equals(action))outgoing();
        else if(!running)startPolling();
        return START_STICKY;
    }
    private PendingIntent activityIntent(String call){
        Intent i=new Intent(this,CallActivity.class).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP|Intent.FLAG_ACTIVITY_CLEAR_TOP);
        if(call!=null){i.putExtra("incoming_call",call);i.setData(android.net.Uri.parse("spidy://incoming/"+call));}
        return PendingIntent.getActivity(this,call==null?1:2,i,PendingIntent.FLAG_UPDATE_CURRENT|PendingIntent.FLAG_IMMUTABLE);
    }
    private PendingIntent actionIntent(String action,int code){
        return PendingIntent.getService(this,code,new Intent(this,PhoneService.class).setAction(action),PendingIntent.FLAG_UPDATE_CURRENT|PendingIntent.FLAG_IMMUTABLE);
    }
    private void showForeground(){
        Notification.Builder b=new Notification.Builder(this,"connection").setSmallIcon(R.drawable.ic_spidy_notification)
            .setContentTitle(inCall?"Spidy · Voice call":"Spidy is available")
            .setContentText(inCall?(muted?"Microphone muted":phase):connectionState)
            .setContentIntent(activityIntent(null)).setOngoing(true).setOnlyAlertOnce(true)
            .addAction(android.R.drawable.ic_menu_close_clear_cancel,inCall?"End call":"Disconnect",actionIntent(inCall?"hangup":"disconnect",3));
        if(inCall)b.setCategory(Notification.CATEGORY_CALL).setUsesChronometer(true).setWhen(System.currentTimeMillis()-(SystemClock.elapsedRealtime()-callStarted));
        int type=ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC;
        if(inCall&&Build.VERSION.SDK_INT>=30)type|=ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE;
        if(Build.VERSION.SDK_INT>=29)startForeground(21,b.build(),type);else startForeground(21,b.build());
    }
    private void changed(){sendBroadcast(new Intent(UPDATE).setPackage(getPackageName()),getPackageName()+".INTERNAL");}
    private void state(String value){phase=value;changed();if(inCall)main.post(this::showForeground);}
    private void startPolling(){
        if(!PhoneApi.validAddress(store.address())){connectionState="Add your laptop address in Connection";changed();stopSelf();return;}
        running=true;int generation=pollGeneration.incrementAndGet();
        worker("spidy-connection",()->{
            while(running&&generation==pollGeneration.get()){
                try{
                    byte[] bytes="{}".getBytes("UTF-8");HttpURLConnection c=PhoneApi.open(store,"/v1/poll",bytes,null);pollConnection=c;
                    JSONObject reply=PhoneApi.read(c,bytes);if(!running||generation!=pollGeneration.get())break;
                    boolean wasConnected=connected;connected=true;connectionState=PhoneApi.isCloud(store.address())?"Spidy Cloud connected":"Laptop connected";
                    if(!wasConnected)main.post(this::showForeground);
                    String status=reply.optString("status");
                    if("ringing".equals(status))incomingCall(reply.optString("call_id"));
                    if(inCall&&"idle".equals(status))finishCall(false,"Call ended on laptop");
                    if("offline".equals(status))throw new Exception("Spidy is restarting. Reconnecting…");
                    changed();
                    if(PhoneApi.isCloud(store.address()))pause(3000); // Cloud polling is immediate; avoid a busy loop/free-quota exhaustion.
                }catch(Exception ex){if(running&&generation==pollGeneration.get()){
                    connected=false;connectionState=friendly(ex,"Laptop unreachable. Check Tailscale on both devices.");changed();pause(3000);
                }}finally{pollConnection=null;}
            }
        });
    }
    private void incomingCall(String id){
        if(!id.matches("[0-9a-f]{32}")||inCall||id.equals(incoming))return;
        incoming=id;
        main.post(()->{
            Notification n=new Notification.Builder(this,"incoming").setSmallIcon(R.drawable.ic_spidy_notification)
                .setContentTitle("Spidy is calling").setContentText("Your Spidy companion · Voice call")
                .setCategory(Notification.CATEGORY_CALL).setPriority(Notification.PRIORITY_MAX).setOngoing(true)
                .setContentIntent(activityIntent(id)).setTimeoutAfter(35000)
                .addAction(android.R.drawable.ic_menu_close_clear_cancel,"Decline",actionIntent("decline",4))
                .addAction(android.R.drawable.ic_lock_silent_mode,"Silence",actionIntent("silence",5))
                .addAction(android.R.drawable.ic_menu_call,"Open call",activityIntent(id)).build();
            getSystemService(NotificationManager.class).notify(22,n);
            try{
                MediaPlayer player=new MediaPlayer();ringtone=player;
                player.setAudioAttributes(new AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_NOTIFICATION_RINGTONE).setContentType(AudioAttributes.CONTENT_TYPE_MUSIC).build());
                try(android.content.res.AssetFileDescriptor file=getResources().openRawResourceFd(R.raw.spidy_ringtone)){
                    player.setDataSource(file.getFileDescriptor(),file.getStartOffset(),file.getLength());
                }
                player.setLooping(true);
                player.setOnPreparedListener(p->{if(ringtone==p&&id.equals(incoming)&&!inCall)p.start();});
                player.setOnErrorListener((p,what,extra)->{if(ringtone==p)ringtone=null;p.release();return true;});
                player.prepareAsync();
            }catch(Exception ex){if(ringtone!=null){ringtone.release();ringtone=null;}}
            main.postDelayed(()->{if(id.equals(incoming)){stopRing();incoming="";store.call("Missed incoming call",0);changed();}},35000);
            changed();
        });
    }
    void decline(String id){
        stopRing();incoming="";store.call("Declined incoming call",0);changed();
        worker("spidy-decline",()->{try{PhoneApi.json(store,"/v1/decision",new JSONObject().put("call_id",id).put("decision","declined"));}catch(Exception ignored){}});
    }
    private void answer(String id){
        if(inCall||id==null||!id.matches("[0-9a-f]{32}"))return;
        stopRing();incoming="";state("connecting");
        worker("spidy-answer",()->{try{
            String session=store.session();
            PhoneApi.json(store,"/v1/decision",new JSONObject().put("call_id",id).put("decision","answered").put("conversation_id",session));
            main.post(()->begin(id,session));
        }catch(Exception ex){state("idle");connectionState=friendly(ex,"Couldn't answer. Please call again.");changed();}});
    }
    private void outgoing(){
        if(inCall||phase.equals("connecting"))return;
        state("connecting");
        worker("spidy-outgoing",()->{try{
            String session=store.session();JSONObject reply=PhoneApi.json(store,"/v1/call",new JSONObject().put("conversation_id",session));
            main.post(()->begin(reply.optString("call_id"),session));
        }catch(Exception ex){connectionState=friendly(ex,"Couldn't reach Spidy.");state("idle");}});
    }
    private void begin(String id,String session){
        if(inCall||!id.matches("[0-9a-f]{32}"))return;
        if(PhoneApi.isCloud(store.address()))reloadCloudVoice();
        callId=id;callSession=session;inCall=true;muted=false;speaker=true;voiceError="";callStarted=SystemClock.elapsedRealtime();int generation=callGeneration.incrementAndGet();
        try{
            oldMode=manager.getMode();oldSpeaker=manager.isSpeakerphoneOn();if(Build.VERSION.SDK_INT>=31)oldDevice=manager.getCommunicationDevice();manager.setMode(AudioManager.MODE_IN_COMMUNICATION);routeSpeaker();
            focus=new AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT)
                .setAudioAttributes(new AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_VOICE_COMMUNICATION).setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build())
                .setOnAudioFocusChangeListener(change->{if(change==AudioManager.AUDIOFOCUS_LOSS)finishCall(true,"Call interrupted by another app");}).build();
            manager.requestAudioFocus(focus);state("connecting");showForeground();
            worker("spidy-audio",()->conversation(generation,id,session));
        }catch(Exception ex){finishCall(true,"Couldn't start microphone. Check app permissions.");}
    }
    private boolean alive(int generation){return inCall&&generation==callGeneration.get();}
    private void conversation(int generation,String id,String session){
        try{
            JSONObject hello=PhoneApi.json(store,"/v1/hello",new JSONObject().put("call_id",id).put("conversation_id",session));
            if(alive(generation))deliver(hello,session,generation);
        }catch(Exception ex){if(alive(generation)){voiceError=friendly(ex,"Couldn't load Spidy's voice. Try speaking or send a message.");changed();}}
        while(alive(generation)){
            if(muted){state("muted");pause(150);continue;}
            state("listening");
            try{
                byte[] pcm=capture(generation);
                if(pcm==null||!alive(generation))continue;
                state("thinking");
                HttpURLConnection c=PhoneApi.open(store,"/v1/turn",pcm,id);voiceConnection=c;
                JSONObject result=PhoneApi.read(c,pcm);voiceConnection=null;
                if(alive(generation))deliver(result,session,generation);
            }catch(Exception ex){if(alive(generation)){
                voiceError=friendly(ex,"Audio interrupted. Check Tailscale and speak again.");state("retrying");pause(1800);
            }}finally{voiceConnection=null;}
        }
    }
    private byte[] capture(int generation)throws Exception {
        if(checkSelfPermission(Manifest.permission.RECORD_AUDIO)!=PackageManager.PERMISSION_GRANTED)throw new Exception("Allow microphone access in Android app permissions to speak with Spidy.");
        int min=AudioRecord.getMinBufferSize(16000,AudioFormat.CHANNEL_IN_MONO,AudioFormat.ENCODING_PCM_16BIT);
        if(min<=0)throw new Exception("This phone doesn't support the microphone format.");
        AudioRecord r=new AudioRecord(MediaRecorder.AudioSource.VOICE_COMMUNICATION,16000,AudioFormat.CHANNEL_IN_MONO,AudioFormat.ENCODING_PCM_16BIT,Math.max(min,5120));
        AcousticEchoCanceler aec=null;NoiseSuppressor ns=null;recorder=r;
        try{
            if(r.getState()!=AudioRecord.STATE_INITIALIZED)throw new Exception("Microphone unavailable. Close other recording apps.");
            try{if(AcousticEchoCanceler.isAvailable()){aec=AcousticEchoCanceler.create(r.getAudioSessionId());if(aec!=null)aec.setEnabled(true);}
                if(NoiseSuppressor.isAvailable()){ns=NoiseSuppressor.create(r.getAudioSessionId());if(ns!=null)ns.setEnabled(true);}}catch(Exception ignored){}
            r.startRecording();if(r.getRecordingState()!=AudioRecord.RECORDSTATE_RECORDING)throw new Exception("Couldn't start the microphone.");
            short[] frame=new short[320];ArrayDeque<byte[]> preroll=new ArrayDeque<>();ByteArrayOutputStream utterance=new ByteArrayOutputStream();
            boolean speech=false;int silent=0,voiced=0;float floor=65;
            while(alive(generation)&&!muted){
                int n=r.read(frame,0,frame.length,AudioRecord.READ_BLOCKING);if(n<=0)throw new Exception("Microphone stopped. End the call and retry.");
                byte[] data=new byte[n*2];double energy=0;
                for(int i=0;i<n;i++){energy+=(double)frame[i]*frame[i];data[2*i]=(byte)frame[i];data[2*i+1]=(byte)(frame[i]>>8);}
                float rms=(float)Math.sqrt(energy/n),threshold=Math.max(180,floor*2.5f);boolean loud=rms>threshold;
                if(!speech){
                    if(!loud)floor=floor*.98f+rms*.02f;
                    preroll.add(data);if(preroll.size()>12)preroll.remove();
                    if(loud){voiced++;if(voiced>=3){speech=true;for(byte[] pre:preroll)utterance.write(pre);state("hearing");}}
                    else voiced=0;
                }else{
                    utterance.write(data);if(loud){silent=0;voiced++;}else silent++;
                    if((silent>=38&&voiced>=8)||utterance.size()>=800000)return utterance.toByteArray();
                }
            }
            return null;
        }finally{
            if(recorder==r)recorder=null;
            try{r.stop();}catch(Exception ignored){}r.release();
            if(aec!=null)aec.release();if(ns!=null)ns.release();
        }
    }
    private void deliver(JSONObject reply,String session,int generation)throws Exception {
        store.add("user",reply.optString("text"),session);store.add("assistant",reply.optString("reply"),session);changed();
        String audio=reply.optString("audio");
        if(audio.isEmpty()&&reply.optBoolean("speak_on_device")&&PhoneApi.isCloud(store.address())){
            state("speaking");cloudSpeech.speak(reply.optString("reply"),()->alive(generation));voiceError="";return;
        }
        if(audio.isEmpty())throw new Exception("No voice audio returned. Check Spidy on the laptop.");
        state("speaking");play(Base64.decode(audio,Base64.DEFAULT),generation);voiceError="";
    }
    private void play(byte[] wav,int generation)throws Exception {
        if(wav.length<44)throw new Exception("Incomplete voice reply.");
        ByteBuffer b=ByteBuffer.wrap(wav).order(ByteOrder.LITTLE_ENDIAN);
        if(b.getInt(0)!=0x46464952||b.getInt(8)!=0x45564157||b.getShort(20)!=1||b.getShort(22)!=1||b.getShort(34)!=16)throw new Exception("Unsupported voice reply.");
        int rate=b.getInt(24),size=b.getInt(40);if(rate<8000||rate>48000||size<=0||size>wav.length-44||size%2!=0)throw new Exception("Incomplete voice reply.");
        AudioTrack t=new AudioTrack.Builder().setAudioAttributes(new AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_VOICE_COMMUNICATION).setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build())
            .setAudioFormat(new AudioFormat.Builder().setSampleRate(rate).setChannelMask(AudioFormat.CHANNEL_OUT_MONO).setEncoding(AudioFormat.ENCODING_PCM_16BIT).build())
            .setTransferMode(AudioTrack.MODE_STREAM).setBufferSizeInBytes(Math.max(4096,AudioTrack.getMinBufferSize(rate,AudioFormat.CHANNEL_OUT_MONO,AudioFormat.ENCODING_PCM_16BIT))).build();
        track=t;
        try{
            if(t.getState()!=AudioTrack.STATE_INITIALIZED)throw new Exception("Phone speaker is unavailable.");
            t.play();int written=0;
            while(written<size&&alive(generation)){int n=t.write(wav,44+written,Math.min(8192,size-written),AudioTrack.WRITE_BLOCKING);if(n<=0)throw new Exception("Phone audio playback failed.");written+=n;}
            // write() queues audio. Wait for the speaker to drain before releasing the track.
            long deadline=SystemClock.elapsedRealtime()+size*1000L/(rate*2)+2500;
            while(alive(generation)&&t.getPlaybackHeadPosition()<written/2&&SystemClock.elapsedRealtime()<deadline)pause(20);
            if(alive(generation)&&t.getPlaybackHeadPosition()<written/2)throw new Exception("Phone playback stalled. Check call volume.");
        }finally{if(track==t)track=null;try{t.stop();}catch(Exception ignored){}t.release();}
    }
    void toggleMute(){muted=!muted;state(muted?"muted":"listening");showForeground();}
    private void routeSpeaker(){
        if(Build.VERSION.SDK_INT>=31){int wanted=speaker?AudioDeviceInfo.TYPE_BUILTIN_SPEAKER:AudioDeviceInfo.TYPE_BUILTIN_EARPIECE;
            for(AudioDeviceInfo device:manager.getAvailableCommunicationDevices())if(device.getType()==wanted&&manager.setCommunicationDevice(device))return;}
        manager.setSpeakerphoneOn(speaker);
    }
    void toggleSpeaker(){speaker=!speaker;routeSpeaker();changed();}
    void sendMessage(String text,String session){
        worker("spidy-message",()->{try{
            JSONObject reply=PhoneApi.json(store,"/v1/message",new JSONObject().put("text",text).put("conversation_id",session));
            store.add("assistant",reply.optString("reply"),session);changed();
        }catch(Exception ex){store.add("system",friendly(ex,"Message failed. Check Tailscale, then resend."),session);changed();}
        finally{CallActivity.sending=false;changed();}});
    }
    void finishCall(boolean notify,String detail){
        if(!inCall)return;String id=callId;inCall=false;callGeneration.incrementAndGet();callId="";muted=false;phase="idle";
        if(cloudSpeech!=null)cloudSpeech.stop();
        if(voiceConnection!=null)voiceConnection.disconnect();
        AudioRecord r=recorder;if(r!=null)try{r.stop();}catch(Exception ignored){}
        AudioTrack t=track;if(t!=null)try{t.pause();t.flush();}catch(Exception ignored){}
        if(focus!=null)manager.abandonAudioFocusRequest(focus);
        if(Build.VERSION.SDK_INT>=31){if(oldDevice!=null)manager.setCommunicationDevice(oldDevice);else manager.clearCommunicationDevice();}
        try{manager.setSpeakerphoneOn(oldSpeaker);manager.setMode(oldMode);}catch(Exception ignored){}
        store.call(detail,Math.max(0,(SystemClock.elapsedRealtime()-callStarted)/1000));connectionState=detail;changed();main.post(this::showForeground);
        if(notify)worker("spidy-hangup",()->{try{PhoneApi.json(store,"/v1/decision",new JSONObject().put("call_id",id).put("decision","hangup"));}catch(Exception ignored){}});
    }
    void silenceIncomingRingtone(){
        main.post(()->{if(ringtone!=null){try{ringtone.stop();}catch(Exception ignored){}ringtone.release();ringtone=null;}});
    }
    private void stopRing(){silenceIncomingRingtone();main.post(()->getSystemService(NotificationManager.class).cancel(22));}
    private static void worker(String name,Runnable action){Thread t=new Thread(action,name);t.setDaemon(true);t.start();}
    private static void pause(long ms){try{Thread.sleep(ms);}catch(InterruptedException ex){Thread.currentThread().interrupt();}}
    private static String friendly(Exception ex,String fallback){return ex instanceof java.io.IOException?fallback:(ex.getMessage()==null?fallback:ex.getMessage());}
    @Override public void onDestroy(){
        running=false;pollGeneration.incrementAndGet();if(pollConnection!=null)pollConnection.disconnect();finishCall(true,"Connection stopped");
        main.removeCallbacksAndMessages(null);stopRing();if(cloudSpeech!=null)cloudSpeech.close();instance=null;connected=false;incoming="";connectionState="Disconnected";changed();super.onDestroy();
    }
}
