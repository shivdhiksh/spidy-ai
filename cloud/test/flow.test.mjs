import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {DatabaseSync} from 'node:sqlite';
import worker,{base64,seal} from '../src/worker.mjs';
import {runReminders} from '../src/reminders.mjs';

function environment(){
  const sqlite=new DatabaseSync(':memory:');sqlite.exec(readFileSync(new URL('../schema.sql',import.meta.url),'utf8'));
  const DB={prepare(query){return {bind(...args){return {first:async()=>sqlite.prepare(query).get(...args)||null,all:async()=>({results:sqlite.prepare(query).all(...args)}),run:async()=>sqlite.prepare(query).run(...args)};}};},async batch(statements){return Promise.all(statements.map(statement=>statement.run()));}};
  return {DB,sqlite,PHONE_KEY:'ab'.repeat(16),TOKEN_KEY:base64(crypto.getRandomValues(new Uint8Array(32))),GOOGLE_CLIENT_ID:'client',GOOGLE_CLIENT_SECRET:'secret',CHAT_MODEL:'mock',AI:{run:async()=>({choices:[{message:{content:'Here is the information you asked for.'}}]})}};
}
async function post(env,path,data={}) {
  const response=await worker.fetch(new Request('https://spidy.account.workers.dev'+path,{method:'POST',headers:{Authorization:'Bearer '+env.PHONE_KEY},body:JSON.stringify(data)}),env);
  return {status:response.status,body:await response.json()};
}
test('reminder calls survive the laptop being off and duplicate cron delivery rings only once',async()=>{
  const env=environment();const due=Math.floor(Date.now()/1000)+120;
  const added=await post(env,'/v1/reminders/add',{title:'Read my day',due,include_calendar:true,include_mail:true});
  assert.equal(added.status,200);
  env.sqlite.prepare('UPDATE reminders SET due=? WHERE id=?').run(due-180,added.body.id);
  const data={calendar:async()=>[{title:'Study',start:{dateTime:'2026-12-02T09:00:00+05:30'}},{title:'Holiday',start:{date:'2026-12-02'}}],mails:async()=>[{from:'teacher@example.com',subject:'Lesson',snippet:'Prepare notes'}]};
  await Promise.all([runReminders(env,data),runReminders(env,data)]);
  const calls=env.sqlite.prepare('SELECT * FROM calls').all();assert.equal(calls.length,1);
  assert.match(calls[0].announcement,/Study/);assert.match(calls[0].announcement,/Holiday on 2026-12-02, all day/);assert.match(calls[0].announcement,/Prepare notes/);
  assert.equal((await post(env,'/v1/reminders/list')).body.reminders.length,0);
});
test('daily reminders advance to the next future slot and cancellation prevents calls',async()=>{
  const env=environment();const due=Math.floor(Date.now()/1000)+120;
  const added=await post(env,'/v1/reminders/add',{title:'Daily briefing',due,repeat:'daily'});
  env.sqlite.prepare('UPDATE reminders SET due=? WHERE id=?').run(due-3*86400,added.body.id);
  await runReminders(env,{mails:async()=>[],calendar:async()=>[]});
  const next=(await post(env,'/v1/reminders/list')).body.reminders[0];assert.equal(next.due,due);
  await post(env,'/v1/reminders/cancel',{id:added.body.id});
  assert.equal((await post(env,'/v1/reminders/list')).body.reminders.length,0);
  assert.equal((await post(env,'/v1/reminders/add',{title:'Past',due:1})).status,502);
});
test('an empty automatic-alert allowlist never contacts Gmail and invalid senders cannot change permissions',async()=>{
  const env=environment();const original=globalThis.fetch;
  await connectGoogle(env);
  globalThis.fetch=async url=>{assert.ok(!url.includes('gmail/'),'Unapproved automatic email access');return Response.json({items:[]});};
  try{
    const reply=await post(env,'/v1/google/alerts',{enabled:true});assert.equal(reply.status,200);
    assert.equal((await post(env,'/v1/preferences/save',{allowed_senders:['not an address']})).status,502);
    assert.deepEqual((await post(env,'/v1/preferences')).body.allowed_senders,[]);
  }finally{globalThis.fetch=original;}
});

async function connectGoogle(env){
  const token=await seal({access_token:'test-access',expires:Date.now()+3600000},env.TOKEN_KEY);
  env.sqlite.prepare('INSERT INTO settings(key,value) VALUES(?,?)').run('google',token);
}
test('natural event-name questions search Google and next-event answers use the first actual match',async()=>{
  const env=environment();await connectGoogle(env);env.AI.run=async()=>assert.fail('A clear event search reached AI');
  const original=globalThis.fetch;let queries=[];
  globalThis.fetch=async value=>{
    const url=new URL(value);queries.push(url.searchParams.get('q'));
    return Response.json({items:[{summary:'COSM EXAM',start:{date:'2026-12-18'}},{summary:'Later exam',start:{date:'2026-12-23'}}]});
  };
  try{
    const next=await post(env,'/v1/message',{text:'When is my next exam?'});
    assert.match(next.body.reply,/COSM EXAM/);assert.doesNotMatch(next.body.reply,/Later exam/);assert.equal(queries[0],'exam');
    const named=await post(env,'/v1/message',{text:'Search my calendar for COSM',conversation_id:'named'});
    assert.match(named.body.reply,/COSM EXAM/);assert.equal(queries[1],'COSM');
    const count=await post(env,'/v1/message',{text:'How many exams do I have in December 2026?',conversation_id:'count'});
    assert.match(count.body.reply,/has 2 events/);assert.equal(queries[2],'exam');
  }finally{globalThis.fetch=original;}
});
test('flexible phrasing uses AI only to plan a validated query, never as the source of event facts',async()=>{
  const env=environment();await connectGoogle(env);
  env.AI.run=async()=>({choices:[{message:{content:JSON.stringify({start:'2026-12-02',end:'2026-12-03',search:'',mode:'list'})}}]});
  const original=globalThis.fetch;let reads=0;
  globalThis.fetch=async value=>{reads++;const url=new URL(value);assert.equal(url.searchParams.get('timeMin'),'2026-12-01T18:30:00.000Z');return Response.json({items:[{summary:'Actual Google appointment',start:{date:'2026-12-02'}}]});};
  try{
    const reply=await post(env,'/v1/message',{text:'Give me the lay of the land in my calendar'});
    assert.match(reply.body.reply,/Actual Google appointment/);assert.equal(reads,1);
    env.AI.run=async()=>({choices:[{message:{content:'You have no events.'}}]});
    const invalid=await post(env,'/v1/message',{text:'Give me the lay of the land in my calendar',conversation_id:'invalid-plan'});
    assert.match(invalid.body.reply,/Which date, date range, or event name/);assert.equal(reads,1);
  }finally{globalThis.fetch=original;}
});
test('a stalled Calendar planner returns clarification instead of leaving the phone waiting',async t=>{
  t.mock.timers.enable({apis:['setTimeout']});
  const env=environment();await connectGoogle(env);
  let started;const entered=new Promise(resolve=>{started=resolve;});
  env.AI.run=()=>{started();return new Promise(()=>{});};
  const pending=post(env,'/v1/message',{text:'Give me the lay of the land in my calendar'});
  await entered;t.mock.timers.tick(10001);
  const result=await pending;assert.equal(result.status,200);
  assert.match(result.body.reply,/Which date, date range, or event name/);
});
test('bare ordinal dates use the previous lookup month and always perform a fresh Calendar request',async()=>{
  const env=environment();await connectGoogle(env);env.AI.run=async()=>assert.fail('Short date reached chat AI');
  const original=globalThis.fetch,starts=[];
  globalThis.fetch=async value=>{
    const url=new URL(value);starts.push(url.searchParams.get('timeMin'));
    return Response.json({items:[{id:'exam',summary:'COSM EXAM',start:{date:'2026-12-18'}}]});
  };
  try{
    await post(env,'/v1/message',{text:'calendar on 1 December 2026',conversation_id:'short-date'});
    const result=await post(env,'/v1/message',{text:'18th',conversation_id:'short-date'});
    assert.match(result.body.reply,/18 December 2026/);assert.match(result.body.reply,/COSM EXAM/);
    await post(env,'/v1/message',{text:'on the 17th?',conversation_id:'short-date'});
    assert.deepEqual(starts,['2026-11-30T18:30:00.000Z','2026-12-17T18:30:00.000Z','2026-12-16T18:30:00.000Z']);
  }finally{globalThis.fetch=original;}
});
test('short dates without a month context ask for clarification instead of inventing Calendar facts',async()=>{
  const env=environment();env.AI.run=async()=>assert.fail('Ambiguous day reached chat AI');
  const result=await post(env,'/v1/message',{text:'18th'});
  assert.match(result.body.reply,/Which month and year/);
});
test('misspelled calendar questions and dated follow-ups query the actual IST date, including all-day events',async()=>{
  const env=environment();await connectGoogle(env);env.AI.run=async()=>assert.fail('Calendar facts reached chat AI');
  const original=globalThis.fetch;let reads=0,renamed=false;
  const year=Number(new Intl.DateTimeFormat('en',{year:'numeric',timeZone:'Asia/Kolkata'}).format(new Date()));
  globalThis.fetch=async value=>{
    const url=new URL(value);assert.ok(url.pathname.includes('/calendar/'));reads++;
    if(url.searchParams.get('timeMin')===`${year}-12-17T18:30:00.000Z`){
      assert.equal(url.searchParams.get('timeMax'),`${year}-12-18T18:30:00.000Z`);
      return Response.json({items:[{id:'exam',summary:renamed?'COSM EXAM updated':'COSM EXAM',start:{date:`${year}-12-18`},end:{date:`${year}-12-19`}}]});
    }
    return Response.json({items:[]});
  };
  try{
    await post(env,'/v1/message',{text:'check calander',conversation_id:'date-test'});
    const result=await post(env,'/v1/message',{text:'on 18th December?',conversation_id:'date-test'});
    assert.match(result.body.reply,/COSM EXAM — all day/);
    renamed=true;const again=await post(env,'/v1/message',{text:'now check again',conversation_id:'date-test'});
    assert.match(again.body.reply,/COSM EXAM updated/);assert.equal(reads,3);
    const other=await post(env,'/v1/message',{text:'check again',conversation_id:'other'});
    assert.match(other.body.reply,/What should I check again/);assert.equal(reads,3);
  }finally{globalThis.fetch=original;}
});
test('direct sender questions read requested mail without granting permanent automatic alerts',async()=>{
  const env=environment();await connectGoogle(env);env.AI.run=async()=>assert.fail('Email facts reached chat AI');
  const original=globalThis.fetch;let reads=0;
  globalThis.fetch=async value=>{
    const url=new URL(value);reads++;
    if(url.pathname.endsWith('/messages')){
      assert.match(url.searchParams.get('q'),/from:"uber@uber.com"/);
      return Response.json({messages:[{id:'uber-test'}]});
    }
    return Response.json({snippet:'Get up to INR 800',payload:{headers:[{name:'From',value:'Uber <uber@uber.com>'},{name:'Subject',value:'Your Uber offer'}]}});
  };
  try{
    const result=await post(env,'/v1/message',{text:'any mailf from uber@uber.com',conversation_id:'mail-test'});
    assert.match(result.body.reply,/Your Uber offer/);assert.match(result.body.reply,/INR 800/);
    const repeated=await post(env,'/v1/message',{text:'check again',conversation_id:'mail-test'});
    assert.match(repeated.body.reply,/Your Uber offer/);assert.equal(reads,4);
    assert.deepEqual((await post(env,'/v1/preferences')).body.allowed_senders,[]);
  }finally{globalThis.fetch=original;}
});
test('plural mails triggers Gmail and failed Google checks cannot turn into all-clear answers',async()=>{
  const env=environment();await connectGoogle(env);env.AI.run=async()=>assert.fail('Google facts reached chat AI');
  const original=globalThis.fetch;let reads=0;
  globalThis.fetch=async()=>{reads++;throw Error('Google is temporarily unavailable.');};
  try{
    const mail=await post(env,'/v1/message',{text:'new mails?'});
    assert.match(mail.body.reply,/couldn't check your email/);assert.doesNotMatch(mail.body.reply,/no matching messages/);
    const calendar=await post(env,'/v1/message',{text:'check calander on 18th December'});
    assert.match(calendar.body.reply,/couldn't check your Calendar/);assert.equal(reads,2);
    const ack=await post(env,'/v1/message',{text:'ok'});assert.doesNotMatch(ack.body.reply,/checked/);assert.equal(reads,2);
  }finally{globalThis.fetch=original;}
});
test('Calendar pagination does not mistake an empty first page for an empty day',async()=>{
  const env=environment();await connectGoogle(env);const original=globalThis.fetch;let reads=0;
  globalThis.fetch=async value=>{
    reads++;const url=new URL(value);
    return url.searchParams.get('pageToken')?Response.json({items:[{summary:'Exam',start:{date:'2026-12-18'}}]}):Response.json({items:[],nextPageToken:'second'});
  };
  try{const reply=await post(env,'/v1/message',{text:'calendar on 18 December 2026'});assert.match(reply.body.reply,/Exam/);assert.equal(reads,2);}
  finally{globalThis.fetch=original;}
});
test('cloud cancel commands go to the laptop rather than pretending to cancel in chat',async()=>{
  const env=environment();env.AI.run=async()=>assert.fail('Cancellation reached chat AI');
  const reply=await post(env,'/v1/message',{text:'cancel'});
  assert.match(reply.body.reply,/laptop is offline/);
});
test('calendar creation is honestly rejected with the current read-only permission',async()=>{
  const env=environment();env.AI.run=async()=>assert.fail('Read-only refusal reached AI');
  const reply=await post(env,'/v1/message',{text:'Create a calendar event tomorrow'});
  assert.match(reply.body.reply,/read-only/);
  assert.equal(env.sqlite.prepare('SELECT count(*) AS count FROM jobs').get().count,0);
});
test('queued mail call rings once, waits for Answer and speaks with the laptop off',async()=>{
  const env=environment();
  const queued=await post(env,'/v1/laptop/notify',{announcement:'There is a new email from your teacher.'});
  assert.equal(queued.status,200);
  const poll=await post(env,'/v1/poll');assert.equal(poll.body.status,'ringing');
  assert.equal(poll.body.call_id,queued.body.call_id);
  assert.equal((await post(env,'/v1/poll')).body.status,'idle');
  assert.equal((await post(env,'/v1/hello',{call_id:poll.body.call_id})).status,502);
  await post(env,'/v1/decision',{call_id:poll.body.call_id,decision:'answered',conversation_id:'conversation'});
  assert.equal((await post(env,'/v1/poll')).body.status,'in_call');
  const greeting=await post(env,'/v1/hello',{call_id:poll.body.call_id});
  assert.equal(greeting.body.reply,'There is a new email from your teacher.');
  assert.equal(greeting.body.speak_on_device,true);
  await post(env,'/v1/decision',{call_id:poll.body.call_id,decision:'hangup'});
  assert.equal((await post(env,'/v1/poll')).body.status,'idle');
});
test('cloud conversation retains history, but an offline laptop never reports Windows success',async()=>{
  const env=environment();
  const chat=await post(env,'/v1/message',{text:'hello',conversation_id:'chat'});
  assert.equal(chat.status,200);assert.match(chat.body.reply,/information/);
  assert.equal(env.sqlite.prepare('SELECT count(*) AS count FROM messages').get().count,2);
  const task=await post(env,'/v1/message',{text:'open notepad',conversation_id:'chat'});
  assert.match(task.body.reply,/laptop is offline/);
  assert.equal(env.sqlite.prepare('SELECT count(*) AS count FROM jobs').get().count,0);
});
test('cloud voice transcribes PCM and requests a speakable answer without reasoning-only output',async()=>{
  const env=environment();let calls=[];
  env.AI.run=async(model,input)=>{
    calls.push({model,input});
    if(model==='@cf/openai/whisper')return {text:'Who created you?'};
    assert.equal(input.chat_template_kwargs.enable_thinking,false);
    return {choices:[{message:{content:'Shiva Dhikshith created me.'}}]};
  };
  const call=await post(env,'/v1/call',{conversation_id:'voice'});
  const response=await worker.fetch(new Request('https://spidy.account.workers.dev/v1/turn',{
    method:'POST',headers:{Authorization:'Bearer '+env.PHONE_KEY,'X-Spidy-Call-ID':call.body.call_id,'X-Spidy-Sample-Rate':'16000'},body:new Uint8Array(6400)
  }),env);
  assert.equal(response.status,200);
  const result=await response.json();
  assert.equal(result.text,'Who created you?');
  assert.equal(result.reply,'Shiva Dhikshith created me.');
  assert.equal(result.speak_on_device,true);
  assert.equal(calls.length,2);
});
test('Google link requests only read permissions and uses expiring PKCE state',async()=>{
  const env=environment();const response=await post(env,'/v1/google/link');
  assert.equal(response.status,200);
  const link=new URL(response.body.url);
  assert.equal(link.origin,'https://accounts.google.com');
  assert.equal(link.searchParams.get('code_challenge_method'),'S256');
  assert.equal(link.searchParams.get('redirect_uri'),'https://spidy.account.workers.dev/oauth/callback');
  assert.ok(link.searchParams.get('scope').split(' ').every(scope=>scope.endsWith('.readonly')));
  assert.equal(env.sqlite.prepare('SELECT count(*) AS count FROM oauth').get().count,1);
});
test('scheduled monitoring skips old inbox mail, detects new mail and queues a real call',async()=>{
  const env=environment();
  await post(env,'/v1/preferences/save',{allowed_senders:['teacher@example.com']});
  env.sqlite.prepare('INSERT INTO settings(key,value) VALUES(?,?)').run('alerts','true');
  const token=await seal({access_token:'test-access',expires:Date.now()+3600000},env.TOKEN_KEY);
  env.sqlite.prepare('INSERT INTO settings(key,value) VALUES(?,?)').run('google',token);
  const original=globalThis.fetch;let mailId='old-mail';
  globalThis.fetch=async url=>{
    if(url.includes('/messages?'))return Response.json({messages:[{id:mailId}]});
    if(url.includes('/messages/'))return Response.json({snippet:'Email content',labelIds:['INBOX','UNREAD'],payload:{headers:[{name:'From',value:'Teacher <teacher@example.com>'},{name:'Subject',value:'Assignment update'}]}});
    if(url.includes('/events?'))return Response.json({items:[]});
    throw Error('Unexpected request '+url);
  };
  try {
    async function tick(){let pending;await worker.scheduled({scheduledTime:Date.UTC(2026,11,1,9,0)},env,{waitUntil(p){pending=p;}});await pending;}
    const enabled=await post(env,'/v1/google/alerts',{enabled:true});assert.equal(enabled.status,200);
    assert.equal(env.sqlite.prepare("SELECT value FROM settings WHERE key='mail_baseline'").get().value,'true');
    assert.equal(env.sqlite.prepare('SELECT count(*) AS count FROM calls').get().count,0);
    mailId='new-mail';await tick();
    const call=env.sqlite.prepare('SELECT * FROM calls').get();
    assert.match(call.announcement,/Assignment update/);
    assert.equal(call.state,'queued');
    await tick();assert.equal(env.sqlite.prepare('SELECT count(*) AS count FROM calls').get().count,1);
  }finally{globalThis.fetch=original;}
});
