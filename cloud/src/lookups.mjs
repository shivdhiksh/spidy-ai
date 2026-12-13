import {calendarIntent,calendarPlan} from './calendar-query.mjs';
// User-requested Google lookups are resolved from API results, never chat predictions.
const months=['january','february','march','april','may','june','july','august','september','october','november','december'];
const monthPattern=months.map(m=>m+'|'+m.slice(0,3)).join('|');
const mailWord=/\b(?:e-?mails?|mails?|mailf|inbox)\b/i;
const calendarWord=/\b(?:calend[ae]rs?|caland[ae]rs?|agenda|meetings?|appointments?|events?|schedules?)\b/i;
const sql=(env,q,...args)=>env.DB.prepare(q).bind(...args);
function indiaDate(current){
  const parts=new Intl.DateTimeFormat('en-GB',{timeZone:'Asia/Kolkata',year:'numeric',month:'numeric',day:'numeric'}).formatToParts(current);
  const get=type=>Number(parts.find(p=>p.type===type).value);
  return {year:get('year'),month:get('month'),day:get('day')};
}
function dayRange(year,month,day){
  const check=new Date(Date.UTC(year,month-1,day));
  if(check.getUTCFullYear()!==year||check.getUTCMonth()!==month-1||check.getUTCDate()!==day)throw Error('That date is not valid. Please give a date such as 18 December 2026.');
  const date=`${year}-${String(month).padStart(2,'0')}-${String(day).padStart(2,'0')}`;
  const start=new Date(date+'T00:00:00+05:30');
  return {start:start.toISOString(),end:new Date(+start+86400000).toISOString(),label:`${day} ${months[month-1][0].toUpperCase()+months[month-1].slice(1)} ${year} (IST)`};
}
export function dateRange(text,current=new Date()){
  const today=indiaDate(current);let match;
  if((match=text.match(/\b(\d{4})-(\d{2})-(\d{2})\b/)))return dayRange(+match[1],+match[2],+match[3]);
  if((match=text.match(/\b(\d{1,2})[\/.](\d{1,2})[\/.](\d{4})\b/)))return dayRange(+match[3],+match[2],+match[1]);
  const dayFirst=new RegExp('\\b(\\d{1,2})(?:st|nd|rd|th)?\\s+(?:of\\s+)?('+monthPattern+')(?:[ ,]+(20\\d{2}))?\\b','i');
  const monthFirst=new RegExp('\\b('+monthPattern+')\\s+(\\d{1,2})(?:st|nd|rd|th)?(?:[ ,]+(20\\d{2}))?\\b','i');
  const span=new RegExp('\\b(?:between |from )?(\\d{1,2})(?:st|nd|rd|th)?\\s*(?:to|and|-)\\s*(\\d{1,2})(?:st|nd|rd|th)?\\s+('+monthPattern+')(?:[ ,]+(20\\d{2}))?\\b','i');
  if((match=text.match(span))){
    const year=+(match[4]||today.year),month=months.findIndex(m=>m.startsWith(match[3].toLowerCase()))+1;
    const first=dayRange(year,month,+match[1]),last=dayRange(year,month,+match[2]);
    if(Date.parse(last.start)<Date.parse(first.start))throw Error('The end date must be after the start date.');
    return {start:first.start,end:last.end,label:first.label+' through '+last.label};
  }
  if((match=text.match(dayFirst)))return dayRange(+(match[3]||today.year),months.findIndex(m=>m.startsWith(match[2].toLowerCase()))+1,+match[1]);
  if((match=text.match(monthFirst)))return dayRange(+(match[3]||today.year),months.findIndex(m=>m.startsWith(match[1].toLowerCase()))+1,+match[2]);
  if(/\b(?:today|tomorrow|yesterday|tonight)\b/i.test(text)){
    const offset=/\bday after tomorrow\b/i.test(text)?2:/\btomorrow\b/i.test(text)?1:/\byesterday\b/i.test(text)?-1:0;
    const shifted=new Date(Date.UTC(today.year,today.month-1,today.day+offset));
    return dayRange(shifted.getUTCFullYear(),shifted.getUTCMonth()+1,shifted.getUTCDate());
  }
  const onlyYear=text.match(/\b(20\d{2})\b/);
  if(onlyYear&&!new RegExp('\\b('+monthPattern+')\\b','i').test(text))return {start:dayRange(+onlyYear[1],1,1).start,end:dayRange(+onlyYear[1]+1,1,1).start,label:onlyYear[1]+' (IST)'};
  const monthOffset=/\bnext month\b/i.test(text)?1:/\blast month\b/i.test(text)?-1:0;
  let namedMonth=text.match(new RegExp('\\b('+monthPattern+')(?:[ ,]+(20\\d{2}))?\\b','i'));
  if(namedMonth?.[1].toLowerCase()==='may'&&/^may (?:i|we|you)\b/i.test(text))namedMonth=null;
  if(namedMonth||/\b(?:this|next|last) month\b/i.test(text)){
    const base=new Date(Date.UTC(today.year,today.month-1+monthOffset,1));
    const year=namedMonth?+(namedMonth[2]||today.year):base.getUTCFullYear(),month=namedMonth?months.findIndex(m=>m.startsWith(namedMonth[1].toLowerCase()))+1:base.getUTCMonth()+1;
    const next=new Date(Date.UTC(year,month,1));
    return {start:dayRange(year,month,1).start,end:dayRange(next.getUTCFullYear(),next.getUTCMonth()+1,1).start,label:months[month-1]+' '+year+' (IST)'};
  }
  const weekdays=['sunday','monday','tuesday','wednesday','thursday','friday','saturday'];
  const currentDay=new Date(Date.UTC(today.year,today.month-1,today.day)),weekday=currentDay.getUTCDay();
  const week=text.match(/\b(this|next|last) week\b/i);
  if(week){
    const offset=week[1].toLowerCase()==='next'?7:week[1].toLowerCase()==='last'?-7:0;
    const first=new Date(+currentDay+(-(weekday+6)%7+offset)*86400000);
    const start=dayRange(first.getUTCFullYear(),first.getUTCMonth()+1,first.getUTCDate()).start;
    return {start,end:new Date(Date.parse(start)+7*86400000).toISOString(),label:week[0]+' starting '+first.toISOString().slice(0,10)+' (IST)'};
  }
  const weekdayMatch=text.match(new RegExp('\\b(?:(this|next|last)\\s+)?('+weekdays.join('|')+')\\b','i'));
  if(weekdayMatch){
    const target=weekdays.indexOf(weekdayMatch[2].toLowerCase()),modifier=(weekdayMatch[1]||'').toLowerCase();
    let delta=(target-weekday+7)%7;
    if(modifier==='next'&&delta===0)delta=7;
    if(modifier==='last')delta=delta===0?-7:delta-7;
    if(modifier==='this')delta=(target+6)%7-(weekday+6)%7;
    const day=new Date(+currentDay+delta*86400000);
    return dayRange(day.getUTCFullYear(),day.getUTCMonth()+1,day.getUTCDate());
  }
  if(/\bweekend\b/i.test(text)){
    const delta=weekday===0?-1:(6-weekday+7)%7;
    const saturday=new Date(+currentDay+delta*86400000);
    const start=dayRange(saturday.getUTCFullYear(),saturday.getUTCMonth()+1,saturday.getUTCDate()).start;
    return {start,end:new Date(Date.parse(start)+2*86400000).toISOString(),label:'the weekend starting '+saturday.toISOString().slice(0,10)+' (IST)'};
  }
  const rolling=text.match(/\bnext (\d{1,3}) days?\b/i);
  if(rolling||/\bupcoming\b/i.test(text)){
    const days=rolling?+rolling[1]:7;if(days<1||days>366)throw Error('Choose a range of 1 to 366 days.');
    const start=dayRange(today.year,today.month,today.day).start;
    return {start,end:new Date(Date.parse(start)+days*86400000).toISOString(),label:'the next '+days+' days (IST)'};
  }
  return null;
}
function senderOf(text){
  const address=text.match(/[a-z0-9.!#$%&'*+/=?^_`{|}~-]+@[a-z0-9-]+(?:\.[a-z0-9-]+)+/i)?.[0];
  if(address)return address.toLowerCase();
  const brand=text.match(/\b(?:from|by)\s+([a-z0-9][a-z0-9 ._-]{0,60})/i)?.[1];
  return brand?brand.replace(/\s+(?:today|tomorrow|yesterday|on|in|since|for|please|again)\b.*$/i,'').trim():'';
}
function clean(value){return String(value||'').replace(/[\r\n\t]+/g,' ').trim();}
function describeEvent(event){
  const title=clean(event.title);
  if(event.start?.date)return title+' — all day';
  const when=new Date(event.start?.dateTime);
  return title+' — '+when.toLocaleString('en-IN',{timeZone:'Asia/Kolkata',day:'numeric',month:'short',hour:'numeric',minute:'2-digit'})+' IST';
}
export async function googleLookup(env,user,sid,{mailSearch,calendarSearch},current=new Date()){
  const raw=await sql(env,'SELECT value FROM settings WHERE key=?','lookup:'+sid).first();
  let previous;try{previous=JSON.parse(raw?.value||'null');}catch{}
  if(previous&&+current-previous.updated>86400000)previous=null;
  const mail=mailWord.test(user),cal=calendarWord.test(user)||calendarIntent(user,previous);
  const again=/^(?:(?:ok(?:ay)?|yes)[, ]+)?(?:(?:now|please)\s+)?(?:check|look|search|read|try)(?:\s+(?:it|that|my (?:mail|calendar)))?\s+again[.!?]?$/i.test(user.trim());
  const dateOnly=/^(?:and\s+|what about\s+|check\s+(?:on\s+)?|on\s+|in\s+)?(?:\d{1,4}(?:st|nd|rd|th)?|(?:this |next |last )?(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|week|month)|today|tomorrow|yesterday|january|february|march|april|may|june|july|august|september|october|november|december)\b/i.test(user.trim());
  const shortDay=user.trim().match(/^(?:(?:and|what about|check(?: on)?|on)\s+)?(?:the\s+)?(\d{1,2})(st|nd|rd|th)?[.!?]?$/i);
  if(!mail&&!cal&&!again&&!dateOnly&&!shortDay)return null;
  if(again&&!previous)return 'What should I check again—your email or Calendar, and for which date or sender?';
  let range;
  try{
    range=dateRange(user,current);
    const contextualDay=shortDay||user.match(/\bon\s+(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?\b/i);
    if(!range&&contextualDay){
      if(!previous?.range?.start)return 'Which month and year do you mean? For example, 18 December 2026.';
      const anchor=indiaDate(new Date(previous.range.start));
      range=dayRange(anchor.year,anchor.month,+contextualDay[1]);
    }
  }catch(error){return error.message;}
  if(!mail&&!cal&&!again&&!range)return null;
  const topic=mail?'mail':cal?'calendar':previous?.topic||'calendar';
  const continuing=previous?.topic===topic&&((!mail&&!cal)||/\bagain\b/i.test(user));
  const sender=topic==='mail'?(senderOf(user)||(continuing?previous.sender:'')):'';
  if(!range&&continuing)range=previous.range;
  let search='',mode='list';
  if(topic==='calendar'){
    const plan=await calendarPlan(env,user,{range,previous,current,continuing},dateRange);
    if(plan.clarify)return plan.clarify;
    range=plan.range;search=plan.search;mode=plan.mode;
  }
  const context={topic,sender,range,search,mode,updated:+current};
  await sql(env,'INSERT INTO settings(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value','lookup:'+sid,JSON.stringify(context)).run();
  const connected=await sql(env,"SELECT value FROM settings WHERE key='google'").first();
  if(!connected)return 'Connect your Google account from the Spidy Phone menu before I can check your '+(topic==='mail'?'email.':'Calendar.');
  try{
    if(topic==='calendar'){
      const result=await calendarSearch(env,{...range,search});let events=result.events;
      if(mode==='next'&&!result.truncated)events=events.slice(0,1);
      if(mode==='last'&&!result.truncated)events=events.slice(-1);
      const filter=search?' matching “'+clean(search)+'”':'';
      if(mode==='count')return `Your primary Google Calendar has ${result.truncated?'at least ':''}${events.length} event${events.length===1?'':'s'}${filter} for ${range.label}.`+(result.truncated?' The search was truncated, so this is not the full count.':'');
      if(!events.length&&result.truncated)return 'The Calendar search was incomplete. I cannot say that date is empty; please narrow the request or try again.';
      if(!events.length)return `I checked your primary Google Calendar for ${range.label} and found no events${filter} there. Other calendars are not included.`;
      return `Your primary Google Calendar for ${range.label}${filter}:\n`+events.slice(0,10).map(describeEvent).join('\n')+(events.length>10||result.truncated?'\nShowing the first 10 matching events.':'');
    }
    const result=await mailSearch(env,{sender,range}),items=result.items;
    const where=sender?' from '+sender:'',period=range?' on '+range.label:' in the last 30 days';
    if(!items.length&&result.truncated)return 'The email search was incomplete. I cannot confirm there are no matching messages; please narrow the sender or date.';
    if(!items.length)return `I checked your Gmail inbox${where}${period} and found no matching messages. This does not include archived mail or spam.`;
    return `I found ${items.length}${result.truncated?' or more':''} inbox message${items.length===1?'':'s'}${where}${period}:\n`+items.slice(0,5).map(m=>`${clean(m.from)} — ${clean(m.subject)||'(no subject)'}${m.snippet?'\n'+clean(m.snippet):''}`).join('\n\n')+(items.length>5?'\nShowing the latest 5 results.':'');
  }catch(error){
    return `I couldn't check your ${topic==='mail'?'email':'Calendar'}, so I don't know whether there are matching ${topic==='mail'?'messages':'events'}. ${error.message||'Try again.'}`;
  }
}
