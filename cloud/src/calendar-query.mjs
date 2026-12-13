// Translate natural questions into bounded, read-only searches. The model only
// proposes query parameters; event facts always come from the Calendar API.
const personalQuestion=/\b(?:when|what|which|how many|show|find|search|check|list|tell|do i|am i|have i|is there|any)\b/i;
export function calendarIntent(user,previous){
  if(personalQuestion.test(user)&&/\b(?:my plans|my day|my week|my month|my commitments|my availability)\b/i.test(user))return true;
  if(/^when(?:\s+is|\s+was|'s)\s+my\b/i.test(user))return true;
  if(personalQuestion.test(user)&&/\b(?:exams?|deadlines?|birthdays?|anniversar(?:y|ies)|dentist|appointments?|meetings?)\b/i.test(user))return true;
  if(personalQuestion.test(user)&&/\b(?:today|tomorrow|tonight|week|weekend|month|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b/i.test(user)&&/\b(?:free|busy|have|happening|planned|plans|coming|schedule)\b/i.test(user))return true;
  return previous?.topic==='calendar'&&/^(?:and |what about |how about |anything |what else|when is |when's |search |find )/i.test(user);
}
function inferredSearch(user){
  const quoted=user.match(/["“]([^"”]{1,100})["”]/)?.[1];if(quoted)return quoted.trim();
  if(/\bexams?\b/i.test(user)){
    const subject=user.match(/\b([a-z0-9]+)\s+exams?\b/i)?.[1]||'';
    return /^(?:my|next|last|previous|upcoming|the|an|any|all|first|which|when|what|is|are|do|have|got|for|about|show|list|check|many)$/i.test(subject)||!subject?'exam':subject+' exam';
  }
  if(/\bdeadlines?\b/i.test(user))return 'deadline';
  if(/\bbirthdays?\b/i.test(user))return 'birthday';
  if(/\banniversar(?:y|ies)\b/i.test(user))return 'anniversary';
  const named=user.match(/(?:\b(?:search|look)\b.*?\bfor\s+|\bfind\s+(?:(?:my|the)\s+)?|\bwhen(?:\s+is|\s+was|'s)\s+(?:(?:my|the|next|last|upcoming)\s+)*)([a-z][a-z0-9 '\-]{0,80})/i)?.[1];
  if(named&&!/^(?:my |the )?(?:calendar|schedule|next event|next meeting)/i.test(named)){
    const search=named.replace(/\s+(?:on|in|at|this|next|tomorrow|today|last)\b.*$/i,'').replace(/[?!.]+$/,'').trim();
    if(!/^(?:events?|meetings?|appointments?)$/i.test(search))return search;
  }
  return '';
}
function yearWindow(current,past=false){
  const start=past?new Date(+current-365*86400000):current;
  return {start:start.toISOString(),end:(past?current:new Date(+current+365*86400000)).toISOString(),label:past?'the past year':'the next year'};
}
export async function calendarPlan(env,user,{range,previous,current,continuing},dateRange){
  let search=inferredSearch(user),mode=/\b(?:next|first|upcoming)\b/i.test(user)&&/\bwhen\b/i.test(user)?'next':'list';
  if(/\b(?:last|previous)\b/i.test(user)&&/\bwhen\b/i.test(user))mode='last';
  if(/\bhow many\b/i.test(user))mode='count';
  if(!search&&continuing)search=previous.search||'';
  if(continuing&&/\bagain\b/i.test(user))mode=previous.mode||mode;
  if(search&&/\bupcoming\b/i.test(user)&&range?.label==='the next 7 days (IST)'&&!/\b(?:week|days|month|today|tomorrow)\b/i.test(user))range=yearWindow(current);
  if(range)return {range,search,mode};
  if(continuing&&previous.range)return {range:previous.range,search,mode};
  if(search)return {range:yearWindow(current,mode==='last'),search,mode};
  if(/\b(?:next event|next meeting|coming up)\b/i.test(user))return {range:yearWindow(current),search:'',mode:'next'};
  if(/\b(?:my plans|my day|planned for me|my agenda)\b/i.test(user))return {range:dateRange('today',current),search:'',mode:'list'};
  if(/^(?:check|show|read|list)?\s*(?:my |the )?(?:google )?(?:calend[ae]r|caland[ae]r|agenda|schedule)[.!?]?$/i.test(user.trim()))return {range:dateRange('today',current),search:'',mode:'list'};
  // Flexible phrasing which the deterministic date/name parser did not resolve.
  let timer;
  try{
    const request=env.AI.run(env.CHAT_MODEL,{messages:[
      {role:'system',content:'Convert the user Calendar question into JSON search parameters, never an answer or event facts. Current time is '+current.toISOString()+'. Timezone Asia/Kolkata. Return only {"start":"YYYY-MM-DD","end":"YYYY-MM-DD","search":"optional event title words","mode":"list|next|last"}. End date is exclusive. Use today for an unspecified agenda, the next year for an undated event-name search. Maximum range 366 days. Never invent appointments. If the question cannot be resolved return {"clarify":"a short clarification question"}.'},
      {role:'user',content:user}
    ],max_completion_tokens:220,chat_template_kwargs:{enable_thinking:false},temperature:0});
    const output=await Promise.race([request,new Promise((_,reject)=>{timer=setTimeout(()=>reject(Error('Calendar interpretation timed out')),10000);})]);
    const raw=String(output.response||output.choices?.[0]?.message?.content||'').replace(/^```(?:json)?\s*|\s*```$/g,'').trim();
    const plan=JSON.parse(raw);
    if(typeof plan.clarify==='string')return {clarify:plan.clarify.slice(0,200)};
    if(!/^\d{4}-\d{2}-\d{2}$/.test(plan.start||'')||!/^\d{4}-\d{2}-\d{2}$/.test(plan.end||''))throw Error('Invalid range');
    const start=dateRange(plan.start,current).start,end=dateRange(plan.end,current).start;
    if(Date.parse(end)<=Date.parse(start)||Date.parse(end)-Date.parse(start)>366*86400000)throw Error('Invalid range');
    return {range:{start,end,label:plan.start+' to '+plan.end+' (end exclusive, IST)'},search:typeof plan.search==='string'?plan.search.slice(0,100):'',mode:['list','next','last'].includes(plan.mode)?plan.mode:'list'};
  }catch{return {clarify:'Which date, date range, or event name should I look for in your Calendar?'};}
  finally{if(timer)clearTimeout(timer);}
}
