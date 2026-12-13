package local.spidy.companion;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.RadialGradient;
import android.graphics.Shader;
import android.view.View;

/** A light, code-drawn particle mask. No video, network asset, or WebView. */
final class SpidyFace extends View {
    private final Paint p=new Paint(Paint.ANTI_ALIAS_FLAG);
    private String state="idle";
    SpidyFace(Context context){super(context);setLayerType(View.LAYER_TYPE_SOFTWARE,null);setContentDescription("Spidy holographic mask");}
    void state(String value){state=value;invalidate();}
    @Override protected void onDraw(Canvas canvas){
        super.onDraw(canvas);
        float w=getWidth(),h=getHeight(),cx=w/2,cy=h/2;
        float r=Math.min(w*.34f,h*.43f),t=android.os.SystemClock.uptimeMillis()/1000f;
        boolean speaking=state.equals("speaking"),thinking=state.equals("thinking"),listening=state.equals("listening");
        float pulse=1+.025f*(float)Math.sin(t*(speaking?7:2));
        p.setShader(new RadialGradient(cx,cy,r*1.5f,new int[]{0x442affd2,0x1522cbaa,0x0022cbaa},null,Shader.TileMode.CLAMP));
        canvas.drawCircle(cx,cy,r*1.5f,p);p.setShader(null);
        p.setStyle(Paint.Style.STROKE);p.setStrokeWidth(1);p.setColor(0x2235e0bb);
        canvas.drawCircle(cx,cy,r*1.13f,p);canvas.drawCircle(cx,cy,r*1.24f,p);
        p.setStyle(Paint.Style.FILL);
        for(int y=-24;y<=24;y++)for(int x=-20;x<=20;x++){
            float nx=x/20f,ny=y/24f;if(nx*nx+ny*ny>1)continue;
            float edge=1-(nx*nx+ny*ny),web=(Math.abs(x)%7==0||Math.abs(y)%8==0)?.8f:.25f;
            int alpha=(int)((35+100*web)*Math.max(.2,edge));p.setColor(Color.argb(alpha,50,220,188));
            canvas.drawCircle(cx+nx*r*.83f*pulse,cy+ny*r*pulse,Math.max(1,r*.006f),p);
        }
        for(int side:new int[]{-1,1}){
            canvas.save();canvas.translate(cx,cy-r*.02f);canvas.scale(side,1);
            float open=thinking?(side==1?.55f:1.08f):(speaking?.9f+.06f*(float)Math.sin(t*6):1);
            Path eye=new Path();eye.moveTo(r*.12f,r*.09f);eye.cubicTo(r*.28f,-r*.12f,r*.51f,-r*.28f,r*.7f,-r*.43f);
            eye.cubicTo(r*.68f,r*.31f*open,r*.4f,r*.52f*open,r*.12f,r*.09f);eye.close();
            p.setColor(0xffd9fff6);p.setShadowLayer(listening?18:10,0,0,0xff5fe8d0);canvas.drawPath(eye,p);p.clearShadowLayer();
            p.setStyle(Paint.Style.STROKE);p.setStrokeWidth(2);p.setColor(0xff38d8b4);canvas.drawPath(eye,p);p.setStyle(Paint.Style.FILL);canvas.restore();
        }
        for(int i=0;i<25;i++){
            float bar=(float)(Math.sin(t*(speaking?10:3)+i*.65)*.5+.5);
            p.setColor(speaking||listening?0xff40ddb6:0xff29473f);
            float bh=(speaking?5+bar*18:3+bar*5);canvas.drawRoundRect(cx+(i-12)*r*.045f,cy+r*1.35f-bh,cx+(i-12)*r*.045f+2,cy+r*1.35f+bh,2,2,p);
        }
        if(isShown())postInvalidateDelayed(40);
    }
}
