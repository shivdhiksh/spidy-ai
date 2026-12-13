package local.spidy.companion;

import android.content.Context;
import android.media.AudioAttributes;
import android.speech.tts.TextToSpeech;
import android.speech.tts.UtteranceProgressListener;
import java.util.Locale;
import java.util.UUID;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.function.BooleanSupplier;

/** Uses the phone's speech engine; cloud voice has no separate paid TTS dependency. */
final class CloudSpeech {
    static final String PIPER_ENGINE="com.k2fsa.sherpa.onnx.tts.engine";
    static boolean piperInstalled(Context context){try{context.getPackageManager().getPackageInfo(PIPER_ENGINE,0);return true;}catch(Exception ex){return false;}}
    static String preferredEngine(Context context){return context.getSharedPreferences("CallActivity",Context.MODE_PRIVATE).getString("voice_engine",piperInstalled(context)?PIPER_ENGINE:"");}
    static String voiceDescription(Context context){return PIPER_ENGINE.equals(preferredEngine(context))&&piperInstalled(context)?"Original Spidy phone voice · Piper Lessac High":"Android system voice · original Piper voice not selected";}
    private final CountDownLatch initialized=new CountDownLatch(1);
    private TextToSpeech engine;
    private volatile boolean ready,failed;
    private volatile String utterance="";
    private volatile CountDownLatch done;
    CloudSpeech(Context context){
        String selected=preferredEngine(context);
        engine=new TextToSpeech(context,status->{
            if(status==TextToSpeech.SUCCESS){
                int result=engine.setLanguage(Locale.US);
                ready=result!=TextToSpeech.LANG_MISSING_DATA&&result!=TextToSpeech.LANG_NOT_SUPPORTED;
                engine.setAudioAttributes(new AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_VOICE_COMMUNICATION).setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build());
                engine.setSpeechRate(PIPER_ENGINE.equals(selected)?1.0f:1.05f);
            }
            initialized.countDown();
        },selected.isEmpty()?null:selected);
        engine.setOnUtteranceProgressListener(new UtteranceProgressListener(){
            public void onStart(String id){}
            public void onDone(String id){finish(id,false);}
            public void onError(String id){finish(id,true);}
        });
    }
    private void finish(String id,boolean error){if(id.equals(utterance)){failed=error;CountDownLatch latch=done;if(latch!=null)latch.countDown();}}
    void speak(String text,BooleanSupplier active)throws Exception {
        if(!initialized.await(30,TimeUnit.SECONDS)||!ready)throw new Exception("The selected phone voice is not ready. Check the call voice in Controls.");
        if(text.trim().isEmpty())return;
        String spoken=text.replaceAll("```[\\s\\S]*?```","The code is included in the conversation.").replaceAll("[*#`]","");
        java.util.regex.Matcher paths=java.util.regex.Pattern.compile("\\b[A-Za-z]:[\\\\/][^\\r\\n]*?(?=[.,;!?](?:\\s|$)|\\r?\\n|$)").matcher(spoken);
        StringBuffer shortSpeech=new StringBuffer();
        while(paths.find()){
            String path=paths.group().trim().replace('\\','/');
            String name=path.substring(path.lastIndexOf('/')+1).replace('_',' ');
            paths.appendReplacement(shortSpeech,java.util.regex.Matcher.quoteReplacement(name));
        }
        paths.appendTail(shortSpeech);spoken=shortSpeech.toString();
        failed=false;done=new CountDownLatch(1);utterance=UUID.randomUUID().toString();
        if(engine.speak(spoken,TextToSpeech.QUEUE_FLUSH,null,utterance)==TextToSpeech.ERROR)throw new Exception("The phone speech engine could not start.");
        long deadline=System.currentTimeMillis()+180000;
        while(active.getAsBoolean()&&System.currentTimeMillis()<deadline&&!done.await(100,TimeUnit.MILLISECONDS)){}
        if(!active.getAsBoolean()){engine.stop();return;}
        if(failed||done.getCount()!=0){engine.stop();throw new Exception("Speech playback stopped. Check the phone voice settings.");}
    }
    void stop(){if(engine!=null)engine.stop();CountDownLatch latch=done;if(latch!=null)latch.countDown();}
    void close(){stop();if(engine!=null)engine.shutdown();}
}
