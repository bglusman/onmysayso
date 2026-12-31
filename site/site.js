// The day at home and the five slides on the first page. No other page needs a script.
const MAYA=["Maya","parent"], THEO=["Theo","a child"], NEW=["Someone new","it hasn't met them"], TV=["The television","a film is on"];
// time, name of the moment, sentence, [who, colour, answer ("" = nothing is said), note]
const DAY=[
 ["7:10","breakfast","Six minutes for the eggs.",[[MAYA,"yes","Six minutes.","Several timers at once are fine. Ask what is still running and it lists them."],[THEO,"yes","Six minutes.","Timers are for everybody who lives here. When his goes off, it doesn't say what it was for."],[NEW,"yes","Six minutes.","Even a stranger gets a timer. It seemed rude not to."]]],
 ["7:45","cold feet","Turn the heat up to 75.",[[MAYA,"yes","Heat's going up to 75.","A grown-up it knows."],[THEO,"no","That one needs a grown-up.","Nobody switched to a kid mode. It told the two voices apart."],[NEW,"no","I don't know you yet, so no.","A stranger can still ask the time."]]],
 ["3:50","homework","Why does the moon change shape?",[[MAYA,"yes","We see more or less of its sunlit side as it goes around us, once in about a month.","Short answers, because that is how Maya wants them."],[THEO,"yes","Good one. What do you think is lighting it up?","You can ask for questions first. Theo works it out, and it tells him when he has."],[NEW,"some","We see more or less of its sunlit side as it goes around us.","General questions are for anybody."]]],
 ["5:30","hands full","Kitchen lights on, hall light off.",[[MAYA,"yes","Kitchen lights on, hall light off.","Two things in one breath."],[THEO,"no","That one needs a grown-up.","Out of the box a child gets no devices at all. Maya can change that, but then he has the lights, the heat and the music."],[NEW,"no","I don't know you yet, so no.","Maya could count a visitor as a guest. Guests may do lights."]]],
 ["6:15","a visitor","Meet Robin.",[[MAYA,"yes","Hi Robin, nice to meet you! May I learn your voice?","Robin is asked, too. Without a yes, nothing is learned."],[THEO,"no","A grown-up has to introduce people.","Otherwise the whole class would live here."],[NEW,"no","I don't know you yet. Ask somebody who lives here.","You can't introduce yourself."]]],
 ["7:20","dinner's done","Play The Sound of Silence.",[[MAYA,"hush","","It says nothing. The song starts, and that is the answer."],[THEO,"no","That one needs a grown-up.","Music counts as a device. He may say “stop”, though. Anybody may."],[NEW,"no","I don't know you yet, so no music from me.","That's one rule you may want to relax for a party."]]],
 ["8:40","bedtime","What did I ask you to remember?",[[MAYA,"yes","To buy lamp oil before Friday.","Ordinary notes are for the household. Had she said “keep this private”, it would be for her alone."],[THEO,"yes","That your library book is due Tuesday.","The same question, another memory. Maya switched it on for him, and it holds only what he said."],[NEW,"no","I don't know you yet, so I have nothing to tell you.","The notes of a house are not for whoever walks in."]]],
 ["9:30","movie night","Turn off the lights.",[[MAYA,"yes","Lights off.","It knows Maya, film or no film."],[TV,"hush","","It heard a voice it doesn't know, with a film on. Nothing happens. This one is in testing."],[THEO,"no","That one needs a grown-up.","Film or no film. He may hold the popcorn."]]],
 ["10:50","last one up","Off the record. What helps against snoring?",[[MAYA,"yes","Sleeping on your side, less wine late, and a doctor if there are pauses in the breathing.","Not kept and not remembered. The model that answers still hears it, so think about where that one lives."],[THEO,"yes","Sleeping on your side helps. Is it you, or somebody in the next room?","Off the record works for Theo too."],[NEW,"some","Sleeping on your side often helps.","It keeps nothing from strangers in any case."]]]];
const $=i=>document.getElementById(i); let at=1,who=0;
const calm=matchMedia("(prefers-reduced-motion:reduce)").matches;
DAY.forEach((d,i)=>{const li=document.createElement("li"),b=document.createElement("button");b.type="button";b.innerHTML="<b>"+d[0]+"</b><span>"+d[1]+"</span>";b.onclick=()=>go(i);li.append(b);$("stops").append(li)});
function go(i,w){at=(i+DAY.length)%DAY.length;who=w||0;draw(true);tell(true)}
// One sentence for somebody who does not see the stage: what was said, by whom, and what came of it.
function tell(all){const d=DAY[at],a=d[3][who];$("tell").textContent=(all?d[0]+", "+d[1]+". “"+d[2]+"” ":"")+a[0][0]+": "+$("ans").textContent+" "+a[3]}
// The three buttons stay, so that nobody loses their place in the page.
const PPL=DAY[0][3].map((_,i)=>{const b=document.createElement("button");b.type="button";b.onclick=()=>{who=i;draw();tell()};return b}); $("ppl").replaceChildren(...PPL);
function draw(move){
  const d=DAY[at],a=d[3][who];
  $("when").textContent=d[0]+", "+d[1]; $("said").textContent="“"+d[2]+"”"; $("said").classList.toggle("long",d[2].length>24);
  $("ans").textContent=a[2]||(a[0]===TV?"Nothing happens.":"The song starts."); $("ans").classList.toggle("silent",!a[2]); $("why").textContent=a[3];
  $("stage").style.setProperty("--bg","var(--"+a[1]+")"); $("count").textContent=(at+1)+" of "+DAY.length+" moments in one day";
  d[3].forEach((x,i)=>{const b=PPL[i];b.innerHTML=x[0][0]+"<small>"+x[0][1]+"</small>";b.setAttribute("aria-pressed",i===who)});
  [...$("stops").querySelectorAll("button")].forEach((b,i)=>b.setAttribute("aria-current",i===at));
  if(move){const b=$("stops").children[at],r=$("rail");r.scrollTo({left:b.offsetLeft-r.offsetLeft-(r.clientWidth-b.clientWidth)/2,behavior:calm?"auto":"smooth"})}
}
$("next").onclick=()=>go(at+1); $("prev").onclick=()=>go(at-1);
$("day").addEventListener("keydown",e=>{const by=e.key==="ArrowRight"?1:e.key==="ArrowLeft"?-1:0;if(!by)return;e.preventDefault();const on=$("stops").contains(document.activeElement);go(at+by);if(on)$("stops").children[at].firstChild.focus({preventScroll:true})});
let x0=null; $("play").addEventListener("touchstart",e=>x0=e.touches[0].clientX,{passive:true});
$("play").addEventListener("touchend",e=>{const dx=e.changedTouches[0].clientX-x0;if(Math.abs(dx)>60)go(at+(dx<0?1:-1))},{passive:true});
$("day").hidden=$("under").hidden=false; draw();

const SL=[["r","Your speaker works for someone else.",""],["k","It answers to a company.","The company decides what it hears, what it keeps, what it suggests and when it stops working. You were asked once, on page nine."],
 ["p","This one moves on my say-so.","It runs on your computer. It listens to the people you name, as far as you let them. Unplug it and it's off."],
 ["r","Your kid says “buy it.”","Your kid isn't you, and it can usually tell. It can't buy anything anyway."],
 ["k","A tape recorder could fool it.","Voice recognition isn't security, and we won't sell it to you as security. It's a good guess about who is asking. You decide what a good guess is enough for."]];
let n=0; const D=$("slides");
function slide(){const s=SL[n];D.dataset.tone=s[0];$("sx").textContent=s[1];$("ss").textContent=s[2];$("sn").textContent=(n+1)+" of "+SL.length;$("on").textContent=n===SL.length-1?"To the page":"Next"}
const KEY="seen-slides"; const seen=()=>{try{return localStorage.getItem(KEY)==="1"}catch{return true}};
let from=null; // the button that opened them; nothing when they opened by themselves
D.addEventListener("close",()=>{(from||$("stage")).focus({preventScroll:!from});try{localStorage.setItem(KEY,"1")}catch{}});
// It starts at the sheet itself, which is read out with its first slide. The first Tab goes to "Skip to the page".
function open(){n=0;slide();$("stell").textContent="";D.showModal();D.focus()}
function to(i){n=i;slide();D.scrollTop=0;const s=SL[n];$("stell").textContent=(n+1)+" of "+SL.length+". "+s[1]+" "+s[2]}
$("short").onclick=()=>{from=$("short");open()}; $("skip").onclick=()=>D.close();
$("on").onclick=()=>{if(n===SL.length-1)D.close();else to(n+1)};
D.addEventListener("keydown",e=>{if(e.key==="ArrowRight"&&n<SL.length-1)to(n+1);if(e.key==="ArrowLeft"&&n)to(n-1)});
let sx=null; D.addEventListener("touchstart",e=>sx=e.touches[0].clientX,{passive:true});
D.addEventListener("touchend",e=>{const dx=e.changedTouches[0].clientX-sx;if(dx<-60)$("on").click();if(dx>60&&n)to(n-1)},{passive:true});
if(!seen()&&!location.hash)open();
