/**
 * Meta (Facebook / Instagram) Ads Pixel & Conversion Event Injector for Prosode.
 *
 * Injects the official Meta Pixel base code (`3409777529158902`, auto-tracking PageView)
 * plus a lightweight `window.ProsodeMetaPixel` helper into all 200 HTML responses via
 * Cloudflare's streaming HTMLRewriter:
 *   - Connect Agent / Open Workspace (`Lead`) — deduped 1x/session
 *   - Prosode Sign Up (`CompleteRegistration`) — deduped 1x/user when created <= 30m ago
 *   - Prosode Purchase (`Purchase`) — deduped 1x/checkout session
 */

export const META_PIXEL_ID = "3409777529158902";

const META_PIXEL_HEAD_SNIPPET = `<!-- Meta Pixel Code -->
<script>
!function(f,b,e,v,n,t,s){if(f.fbq)return;n=f.fbq=function(){n.callMethod?
n.callMethod.apply(n,arguments):n.queue.push(arguments)};if(!f._fbq)f._fbq=n;
n.push=n;n.loaded=!0;n.version='2.0';n.queue=[];t=b.createElement(e);t.async=!0;
t.src=v;s=b.getElementsByTagName(e)[0];s.parentNode.insertBefore(t,s)}(window,
document,'script','https://connect.facebook.net/en_US/fbevents.js');
fbq('init','${META_PIXEL_ID}');
fbq('track','PageView');
(function(){
  var CTA_IDS={heroConnectAgentBtn:1,closingConnectAgentBtn:1,connectModalCopyBtn:1,connectModalCursorLink:1,copyDevCodeBtn:1};
  var APP_HREF_RE=/^\\/(?:(?:fr|de|ja|es)\\/)?app(?:\\/|$|\\?|#)/i;
  function safeTrack(ev,params,opts){
    try{
      if(typeof window.fbq!=='function')return;
      if(opts)window.fbq('track',ev,params||{},opts);
      else window.fbq('track',ev,params||{});
    }catch(_){}
  }
  function isRecentIso(ts,maxAgeMs){
    if(!ts)return false;
    var s=String(ts).trim();
    if(s.indexOf('T')===-1&&s.indexOf(' ')!==-1)s=s.replace(' ','T')+'Z';
    else if(s.indexOf('Z')===-1&&!/[+-]\\d\\d:?\\d\\d$/.test(s))s+='Z';
    var ms=Date.parse(s);
    if(!Number.isFinite(ms))return false;
    var age=Date.now()-ms;
    return age>=-60000&&age<=maxAgeMs;
  }
  function trackCta(){
    try{
      if(sessionStorage.getItem('prosode_meta_cta_v1')==='1')return;
      sessionStorage.setItem('prosode_meta_cta_v1','1');
    }catch(_){}
    safeTrack('Lead',{content_name:'connect_agent_cta'});
  }
  function trackSignUp(userId,createdAt){
    if(!userId||!isRecentIso(createdAt,1800000))return false;
    var key='prosode_meta_su_'+String(userId);
    try{
      if(localStorage.getItem(key)==='1')return false;
      localStorage.setItem(key,'1');
    }catch(_){}
    safeTrack('CompleteRegistration',{status:'registered',content_name:'prosode_account'},{eventID:'su_'+String(userId)});
    return true;
  }
  function trackPurchase(conversionId,valueUsd){
    var cid=String(conversionId||('co_'+Math.floor(Date.now()/60000)));
    var key='prosode_meta_pu_'+cid;
    try{
      if(localStorage.getItem(key)==='1')return false;
      localStorage.setItem(key,'1');
    }catch(_){}
    var p={currency:'USD',content_name:'prosode_credits'};
    if(Number.isFinite(Number(valueUsd))&&Number(valueUsd)>0)p.value=Number(valueUsd);
    safeTrack('Purchase',p,{eventID:'pu_'+cid});
    return true;
  }
  window.ProsodeMetaPixel={id:'${META_PIXEL_ID}',trackCta:trackCta,trackSignUp:trackSignUp,trackPurchase:trackPurchase};
  if(/^\\/oauth\\/authorize/i.test(window.location.pathname||'')){trackCta();}
  document.addEventListener('click',function(ev){
    var el=ev.target&&ev.target.closest?ev.target.closest('a,button'):null;
    if(!el)return;
    if(el.id&&CTA_IDS[el.id]){trackCta();return;}
    if(el.tagName==='A'){
      var href=el.getAttribute('href')||'';
      if(APP_HREF_RE.test(href)){trackCta();}
    }
  },true);
})();
</script>
<!-- End Meta Pixel Code -->`;

export function maybeInjectMetaPixel(request, response) {
  if (!request || !response) return response;
  if (String(request.method || "").toUpperCase() !== "GET") return response;
  if (response.status !== 200) return response;
  const ct = String(response.headers.get("Content-Type") || "").toLowerCase();
  if (!ct.includes("text/html")) return response;
  if (typeof HTMLRewriter !== "function") return response;

  try {
    return new HTMLRewriter()
      .on("head", {
        element(el) {
          el.append(META_PIXEL_HEAD_SNIPPET, { html: true });
        },
      })
      .transform(response);
  } catch (err) {
    console.error("Meta pixel HTMLRewriter skipped:", err);
    return response;
  }
}
