import test from 'node:test';
import assert from 'node:assert/strict';
import worker, {authorized,base64,pcmToWav,seal,unseal} from '../src/worker.mjs';

test('unauthorized callers cannot access Google data or AI', async()=>{
  let reached=false;
  const env={PHONE_KEY:'ab'.repeat(16),DB:{prepare(){reached=true;throw Error('must not access');}},AI:{run(){reached=true;throw Error('must not access');}}};
  for(const path of ['/v1/message','/v1/turn','/v1/google/link','/v1/laptop/poll']){
    const response=await worker.fetch(new Request('https://spidy.example'+path,{method:'POST',body:'{}'}),env);
    assert.equal(response.status,404);
  }
  assert.equal(reached,false);
  assert.equal(await authorized(new Request('https://spidy.example',{headers:{Authorization:'Bearer '+env.PHONE_KEY}}),env.PHONE_KEY),true);
});
test('Google refresh tokens are encrypted and tampering fails', async()=>{
  const key=base64(crypto.getRandomValues(new Uint8Array(32)));
  const token={refresh_token:'sensitive-refresh-token',access_token:'sensitive-access'};
  const encrypted=await seal(token,key);
  assert.ok(!encrypted.includes('sensitive'));
  assert.deepEqual(await unseal(encrypted,key),token);
  const parts=encrypted.split('.');
  parts[0]=(parts[0][0]==='a'?'b':'a')+parts[0].slice(1);
  await assert.rejects(unseal(parts.join('.'),key));
});
test('phone PCM is converted into a valid mono 16 kHz wave without losing samples',()=>{
  const pcm=new Uint8Array(16000);pcm[2]=124;
  const wav=pcmToWav(pcm.buffer),v=new DataView(wav.buffer);
  assert.equal(new TextDecoder().decode(wav.subarray(0,4)),'RIFF');
  assert.equal(v.getUint32(24,true),16000);
  assert.equal(v.getUint32(40,true),pcm.length);
  assert.equal(v.getUint16(22,true),1);
  assert.deepEqual(wav.subarray(44),pcm);
  for(const bad of [0,5,1000000])assert.throws(()=>pcmToWav(new ArrayBuffer(bad)));
});
test('OAuth callbacks without a matching single-use state cannot connect an account',async()=>{
  let encrypted=false;
  const env={DB:{prepare(){return {bind(){return {first:async()=>null,run:async()=>{encrypted=true;}};}};}}};
  const response=await worker.fetch(new Request('https://spidy.example/oauth/callback?state=invalid&code=code'),env);
  assert.equal(response.status,400);assert.equal(encrypted,false);
});
