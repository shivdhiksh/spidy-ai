const sql=(env,q,...args)=>env.DB.prepare(q).bind(...args);
export async function preferences(env){
  const raw=await sql(env,"SELECT value FROM settings WHERE key='allowed_senders'").first();
  return {allowed_senders:raw?JSON.parse(raw.value):[]};
}
export async function savePreferences(env,data){
  if(!Array.isArray(data.allowed_senders)||data.allowed_senders.length>50)throw Error('Enter up to 50 allowed email addresses.');
  const allowed=[...new Set(data.allowed_senders.map(value=>String(value).trim().toLowerCase()))];
  if(allowed.some(value=>value.length>254||! /^[a-z0-9.!#$%&'*+/=?^_`{|}~-]+@[a-z0-9-]+(?:\.[a-z0-9-]+)+$/.test(value)))throw Error('Use complete sender email addresses, one per line.');
  await env.DB.batch([
    sql(env,"INSERT INTO settings(key,value) VALUES('allowed_senders',?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",JSON.stringify(allowed)),
    sql(env,"INSERT INTO settings(key,value) VALUES('mail_baseline','false') ON CONFLICT(key) DO UPDATE SET value='false'")
  ]);
  return {allowed_senders:allowed};
}
export async function listReminders(env){
  return (await sql(env,'SELECT id,title,due,repeat,include_calendar,include_mail FROM reminders WHERE enabled=1 ORDER BY due LIMIT 50').all()).results||[];
}
export async function addReminder(env,data){
  const title=String(data.title||'').trim(),due=Number(data.due),repeat=data.repeat||'once';
  const current=Math.floor(Date.now()/1000);
  if(!title||title.length>250)throw Error('Give the reminder a title under 250 characters.');
  if(!Number.isSafeInteger(due)||due<=current||due>current+366*86400)throw Error('Choose a future date within the next year.');
  if(!['once','daily','weekly'].includes(repeat))throw Error('Choose once, daily or weekly.');
  if((await listReminders(env)).length>=50)throw Error('You already have 50 active reminders. Cancel one first.');
  const id=crypto.randomUUID().replaceAll('-','');
  await sql(env,'INSERT INTO reminders(id,title,due,repeat,include_calendar,include_mail) VALUES(?,?,?,?,?,?)',id,title,due,repeat,data.include_calendar===true?1:0,data.include_mail===true?1:0).run();
  return {id,title,due,repeat};
}
export async function cancelReminder(env,data){
  if(!/^[a-f0-9]{32}$/.test(data.id||''))throw Error('Choose a reminder to cancel.');
  await sql(env,'UPDATE reminders SET enabled=0 WHERE id=?',data.id).run();return {ok:true};
}
export async function runReminders(env,{mails,calendar}){
  const current=Math.floor(Date.now()/1000);
  const due=(await sql(env,'SELECT * FROM reminders WHERE enabled=1 AND due<=? ORDER BY due LIMIT 10',current).all()).results||[];
  for(const reminder of due){
    const pieces=["Hi, it's Spidy. Your reminder: "+reminder.title+'.'];
    if(reminder.include_calendar){
      try{const events=await calendar(env);pieces.push(events.length?'On your calendar: '+events.slice(0,5).map(e=>e.title+(e.start.dateTime?' at '+new Date(e.start.dateTime).toLocaleString('en-IN',{timeZone:'Asia/Kolkata',month:'short',day:'numeric',hour:'numeric',minute:'2-digit'}):' on '+e.start.date+', all day')).join('. '):'There are no upcoming calendar events in the next day.');}
      catch{pieces.push('I could not check your calendar right now. Reconnect Google if access has expired.');}
    }
    if(reminder.include_mail){
      try{const inbox=await mails(env);pieces.push(inbox.length?'Recent allowed mail: '+inbox.slice(0,3).map(m=>'From '+m.from+', subject '+m.subject+'. '+m.snippet).join('. '):'There are no recent messages from your allowed senders.');}
      catch{pieces.push('I could not check your allowed mail right now.');}
    }
    const interval=reminder.repeat==='daily'?86400:reminder.repeat==='weekly'?604800:0;
    const next=interval?reminder.due+(Math.floor((current-reminder.due)/interval)+1)*interval:reminder.due;
    const digest=new Uint8Array(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(reminder.id+':'+reminder.due)));
    const call=Array.from(digest.slice(0,16),b=>b.toString(16).padStart(2,'0')).join('');
    // D1 batch is transactional. Repeated/concurrent cron deliveries cannot ring twice.
    await env.DB.batch([
      sql(env,"INSERT INTO calls(id,state,started,announcement) SELECT ?,'queued',?,? FROM reminders WHERE id=? AND enabled=1 AND due=?",call,current,pieces.join(' ').slice(0,2500),reminder.id,reminder.due),
      sql(env,'UPDATE reminders SET due=?,enabled=? WHERE id=? AND enabled=1 AND due=?',next,interval?1:0,reminder.id,reminder.due)
    ]);
  }
}
