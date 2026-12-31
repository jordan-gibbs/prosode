/**
 * X (Twitter) Ads Pixel & Conversion Event Injector for Prosode.
 *
 * Injects the official X base pixel (`rnc5c`, auto-tracking Landing page views &
 * Site visits) plus a lightweight `window.ProsodeXPixel` helper into all 200 HTML
 * responses via Cloudflare's streaming HTMLRewriter:
 *   - Connect Agent / Open Workspace (`tw-rnc5c-rnlnd`, Add to cart) — deduped 1x/session
 *   - Prosode Sign Up (`tw-rnc5c-rnlnc`, Sign up) — deduped 1x/user when created <= 30m ago
 *   - Prosode Purchase (`tw-rnc5c-rnlng`, Purchase) — deduped 1x/checkout session
 */

export const X_PIXEL_ID = "rnc5c";
export const X_EVENT_SIGNUP = "tw-rnc5c-rnlnc";
export const X_EVENT_CTA = "tw-rnc5c-rnlnd";
export const X_EVENT_PURCHASE = "tw-rnc5c-rnlng";

const X_PIXEL_HEAD_SNIPPET = `<!-- X conversion tracking base code -->
<script>
!function(e,t,n,s,u,a){e.twq||(s=e.twq=function(){s.exe?s.exe.apply(s,arguments):s.queue.push(arguments);
},s.version='1.1',s.queue=[],u=t.createElement(n),u.async=!0,u.src='https://static.ads-twitter.com/uwt.js',
a=t.getElementsByTagName(n)[0],a.parentNode.insertBefore(u,a))}(window,document,'script');
twq('config','${X_PIXEL_ID}');
(function(){
  var CTA_IDS={heroConnectAgentBtn:1,closingConnectAgentBtn:1,connectModalCopyBtn:1,connectModalCursorLink:1,copyDevCodeBtn:1};
  var APP_HREF_RE=/^\\/(?:(?:fr|de|ja|es)\\/)?app(?:\\/|$|\\?|#)/i;
  function safeEvent(id,params){
    try{if(typeof window.twq==='function')window.twq('event',id,params||{});}catch(_){}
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
      if(sessionStorage.getItem('prosode_x_cta_v1')==='1')return;
      sessionStorage.setItem('prosode_x_cta_v1','1');
    }catch(_){}
    safeEvent('${X_EVENT_CTA}',{});
  }
  function trackSignUp(userId,createdAt){
    if(!userId||!isRecentIso(createdAt,1800000))return false;
    var key='prosode_x_su_'+String(userId);
    try{
      if(localStorage.getItem(key)==='1')return false;
      localStorage.setItem(key,'1');
    }catch(_){}
    safeEvent('${X_EVENT_SIGNUP}',{conversion_id:String(userId)});
    return true;
  }
  function trackPurchase(conversionId,valueUsd){
    var cid=String(conversionId||('co_'+Math.floor(Date.now()/60000)));
    var key='prosode_x_pu_'+cid;
    try{
      if(localStorage.getItem(key)==='1')return false;
      localStorage.setItem(key,'1');
    }catch(_){}
    var p={conversion_id:cid,currency:'USD'};
    if(Number.isFinite(Number(valueUsd))&&Number(valueUsd)>0)p.value=Number(valueUsd);
    safeEvent('${X_EVENT_PURCHASE}',p);
    return true;
  }
  window.ProsodeXPixel={id:'${X_PIXEL_ID}',trackCta:trackCta,trackSignUp:trackSignUp,trackPurchase:trackPurchase};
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
<!-- End X conversion tracking base code -->`;

export function maybeInjectXPixel(request, response) {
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
          el.append(X_PIXEL_HEAD_SNIPPET, { html: true });
        },
      })
      .transform(response);
  } catch (err) {
    console.error("X pixel HTMLRewriter skipped:", err);
    return response;
  }
}
