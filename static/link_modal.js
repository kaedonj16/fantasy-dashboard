    (function(){
      window.openLinkModal=function(){
        var m=document.getElementById('linkModal'); if(!m)return;
        // More sheet (open) stacks above --z-modal; dismiss so the dialog isn't
        // trapped behind the menu on phones (users had to swipe the sheet away).
        if(window.brCloseMoreSheet) window.brCloseMoreSheet();
        m.style.display='flex';
        // Select-league-then-login: everyone picks a league first; the Google
        // sign-in happens on Add (see linkAdd) if there's no account yet.
        var gate=document.getElementById('linkAccountGate'), body=document.getElementById('linkBody');
        if(gate) gate.style.display='none';
        if(body) body.style.display='block';
      };
      window.closeLinkModal=function(){ var m=document.getElementById('linkModal'); if(m)m.style.display='none'; };
      document.addEventListener('keydown',function(e){ if(e.key==='Escape')window.closeLinkModal&&window.closeLinkModal(); });
      window.linkTab=function(p){
        document.querySelectorAll('.link-tab').forEach(function(b){ b.classList.toggle('active',b.dataset.lp===p); });
        document.querySelectorAll('.link-pane').forEach(function(pane){ pane.style.display=pane.dataset.lp===p?'block':'none'; });
        linkSetMsg('','');
      };
      // Open the link modal already pointed at a specific league's team picker, so
      // "Link my team" on a not-yet-linked league is one click (no re-typing the
      // id, right season preserved). ESPN/Yahoo/MFL/Fleaflicker load the team list;
      // Sleeper lands on the username lookup.
      window.linkMyTeam=function(platform, leagueId, season){
        if(window.openLinkModal) window.openLinkModal();
        platform=String(platform||'').toLowerCase();
        leagueId=String(leagueId||'');
        var yr=season?String(season):'';
        if(window.linkTab) window.linkTab(platform);
        function fill(id,val){ var el=document.getElementById(id); if(el && val) el.value=val; }
        function mineId(teams){
          var hit=(teams||[]).find(function(t){ return t && t.is_mine; });
          return hit?hit.team_id:null;
        }
        if(platform==='espn'){
          fill('linkEspnId', leagueId); fill('linkEspnSeason', yr);
          var box=document.getElementById('linkEspnResult'); if(box) box.innerHTML='';
          linkSetMsg('Loading teams…','');
          fetch('/api/link/espn/preview?league_id='+encodeURIComponent(leagueId)+(yr?'&season='+encodeURIComponent(yr):''))
            .then(function(r){return r.json();}).then(function(d){
              if(!d.ok){ linkSetMsg(d.error||'Could not load teams. Connect the league below.','err'); return; }
              linkSetMsg('Pick your team in this league.','');
              renderTeamPick(box||document.getElementById('linkEspnResult'),'espn',d.league_id,d.season,d.name,d.teams||[],mineId(d.teams));
            }).catch(function(){ linkSetMsg('Network error.','err'); });
        } else if(platform==='yahoo'){
          fill('linkYahooId', leagueId);
          if(window.linkYahooPreview) window.linkYahooPreview();
        } else if(platform==='mfl'){
          fill('linkMflId', leagueId); fill('linkMflSeason', yr);
          if(window.setMflMethod) window.setMflMethod('public');
          if(window.linkMflConnect) window.linkMflConnect();
        } else if(platform==='fleaflicker'){
          fill('linkFleaId', leagueId); fill('linkFleaSeason', yr);
          if(window.setFleaMethod) window.setFleaMethod('public');
          if(window.linkFleaConnect) window.linkFleaConnect();
        } else {
          linkSetMsg('Look up your Sleeper username to attach this league.','');
        }
      };
      function linkSetMsg(t,kind){ var el=document.getElementById('linkMsg'); if(!el)return; el.textContent=t||''; el.className='link-msg'+(kind?' '+kind:''); }
      function esc(s){ return String(s==null?'':s).replace(/[&<>"]/g,function(c){return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c];}); }
      function readEspnJson(r){
        return r.text().then(function(body){
          try{return JSON.parse(body);}catch(e){
            var status=r.status?' (HTTP '+r.status+')':'';
            throw new Error('The server returned an invalid response'+status+'. Please try again; if this continues, refresh the page.');
          }
        });
      }
      function withCheckout(payload){
        payload=payload||{};
        if(window.__brCheckoutPlan) payload.checkout_plan=String(window.__brCheckoutPlan);
        return payload;
      }
      function linkAdd(platform,league_id,season,team_id,name,btn){
        var hasAcct=!!window._hasAccount;
        var checkoutPlan=window.__brCheckoutPlan;
        if(btn){ btn.disabled=true; btn.textContent=hasAcct?(checkoutPlan?'Continuing…':'Adding…'):'Continuing…'; }
        var payload=withCheckout({platform:platform,league_id:league_id,season:season,team_id:team_id,name:name});
        // Sleeper add/pending both key off the username the user looked up with:
        // /api/link/add verifies league membership through it (and sets team_id),
        // and /api/link/pending stashes it to set the viewer after Google. Without
        // it the server can't resolve the Sleeper user ("Could not verify …").
        if(platform==='sleeper'){ var su=document.getElementById('linkSleeperUser'); var uv=su?(su.value||'').trim():''; if(uv)payload.username=uv; }
        // With an account: save straight away. Without: stash the pick and send
        // the user to Google; the callback attaches it and lands them in-league.
        fetch(hasAcct?'/api/link/add':'/api/link/pending',{method:'POST',headers:{'Content-Type':'application/json'},
          body:JSON.stringify(payload)})
          .then(function(r){return r.json();}).then(function(d){
            if(d.ok){
              if(hasAcct){
                if(checkoutPlan && typeof window._initiatePurchaseWithLeague==='function'){
                  if(window.__brctx){
                    window.__brctx.leagueId=String(league_id);
                    if(platform) window.__brctx.platform=platform;
                    if(season) window.__brctx.season=Number(season)||window.__brctx.season;
                  }
                  var cta=window.__brCheckoutBtn;
                  window.__brCheckoutPlan=null;
                  window.__brCheckoutBtn=null;
                  if(window.closeLinkModal) window.closeLinkModal();
                  window._initiatePurchaseWithLeague(checkoutPlan, cta, String(league_id));
                  return;
                }
                linkSetMsg('Added '+(name||'league')+'. Refreshing…','ok');
                if(btn){ btn.textContent='Added ✓'; } setTimeout(function(){ location.reload(); },900); }
              else { linkSetMsg(checkoutPlan?'League saved. Continue with Google to subscribe…':'Saved. Signing you in with Google…','ok');
                location.href=d.auth_url||'/auth/google'; }
            }
            else { linkSetMsg(d.error||'Could not add that league.','err'); if(btn){ btn.disabled=false; btn.textContent=checkoutPlan?'Choose':'Add'; } }
          }).catch(function(){ linkSetMsg('Network error.','err'); if(btn){ btn.disabled=false; btn.textContent=checkoutPlan?'Choose':'Add'; } });
      }
      window.linkSleeperLookup=function(){
        var u=(document.getElementById('linkSleeperUser').value||'').trim();
        var box=document.getElementById('linkSleeperList');
        if(!u){ linkSetMsg('Enter your Sleeper username.','err'); return; }
        linkSetMsg('Looking up…',''); box.innerHTML='';
        fetch('/api/sleeper-user-leagues?username='+encodeURIComponent(u)).then(function(r){return r.json();}).then(function(d){
          if(!d.ok||!(d.leagues||[]).length){ linkSetMsg(d.error||'No leagues found for that username.','err'); return; }
          linkSetMsg('','');
          box.innerHTML=d.leagues.map(function(l){
            return '<div class="link-item"><span>'+esc(l.label||l.name)+'</span>'+
              '<button type="button" class="link-add" data-lid="'+esc(l.league_id)+'" data-season="'+esc(l.season||'')+'" data-name="'+esc(l.name||l.label)+'">'+(window.__brCheckoutPlan?'Choose':'Add')+'</button></div>';
          }).join('');
          box.querySelectorAll('.link-add').forEach(function(b){ b.addEventListener('click',function(){
            linkAdd('sleeper', b.dataset.lid, b.dataset.season?Number(b.dataset.season):null, null, b.dataset.name, b); }); });
        }).catch(function(){ linkSetMsg('Network error.','err'); });
      };
      function renderTeamPick(box, platform, league_id, season, name, teams, myId){
        var opts=teams.map(function(t){ return '<option value="'+esc(t.team_id)+'"'+(String(t.team_id)===String(myId)?' selected':'')+'>'+esc(t.name)+'</option>'; }).join('');
        box.innerHTML='<div class="link-item"><span>'+esc(name)+'</span></div>'+
          (teams.length?'<select class="link-sel" id="linkTeamSel">'+opts+'</select>':'')+
          '<div style="margin-top:10px;text-align:right;"><button type="button" class="link-btn" id="linkConfirm">'+(window.__brCheckoutPlan?'Choose league':'Add league')+'</button></div>';
        if(teams.length && window.initCustomSelects) window.initCustomSelects(box);
        document.getElementById('linkConfirm').addEventListener('click',function(){
          var sel=document.getElementById('linkTeamSel');
          linkAdd(platform, league_id, season, sel?sel.value:null, name, this);
        });
      }
      var espnMethod='public';
      function brLinkParseCookies(text){
        text=String(text||''); var swid='',s2='';
        text.split(';').forEach(function(part){
          var i=part.indexOf('='); if(i<0) return;
          var k=part.slice(0,i).trim().toLowerCase(), v=part.slice(i+1).trim();
          if(v.charAt(0)==='"'&&v.charAt(v.length-1)==='"') v=v.slice(1,-1);
          if(k==='espn_s2'||k==='espn-s2') s2=v; else if(k==='swid') swid=v;
        });
        return {swid:swid,espn_s2:s2};
      }
      (function(){var b=document.getElementById('linkEspnBlob');if(!b)return;b.addEventListener('input',function(){
        var st=document.getElementById('linkEspnBlobStatus');if(!st)return;var p=brLinkParseCookies(b.value);
        if(p.swid&&p.espn_s2){st.textContent='✓ Found SWID and espn_s2. Connect below.';st.style.color='var(--win)';}
        else if(b.value.trim()){st.textContent='Paste the whole cookie string; we pull out SWID and espn_s2 when you connect.';st.style.color='var(--text-muted)';}
        else{st.textContent='';}
      });})();
      window.setEspnMethod=function(method){
        espnMethod=(method==='private'||method==='email')?method:'public';
        var isEmail=espnMethod==='email',isPrivate=espnMethod==='private';
        document.querySelectorAll('.espn-method').forEach(function(b){var on=b.dataset.method===espnMethod;b.classList.toggle('active',on);b.setAttribute('aria-pressed',on?'true':'false');});
        document.getElementById('espnPrivateFields').style.display=isPrivate?'block':'none';
        var emailFields=document.getElementById('espnEmailFields');if(emailFields)emailFields.style.display=isEmail?'block':'none';
        document.getElementById('espnMethodHelp').textContent=isEmail?"Sign in with the email on your ESPN account and we'll email you a 6-digit code -- no cookies needed.":isPrivate?'Connect a private ESPN league using its League ID and ESPN session credentials.':'Connect a publicly accessible ESPN league using its League ID.';
        document.getElementById('linkEspnSwid').value=''; document.getElementById('linkEspnS2').value=''; (function(){var b=document.getElementById('linkEspnBlob');if(b)b.value='';var s=document.getElementById('linkEspnBlobStatus');if(s)s.textContent='';})(); linkSetMsg('','');
        var connectBtn=document.getElementById('linkEspnConnect');
        if(isEmail){connectBtn.textContent='Email me a code';connectBtn.classList.remove('google-continue-btn');}
        else{var googleConnect=isPrivate&&!window._hasAccount;connectBtn.textContent=googleConnect?'Sign in with Google to Connect':'Connect League';connectBtn.classList.toggle('google-continue-btn',googleConnect);}
      };
      window.linkEspnConnect=function(){
        var id=(document.getElementById('linkEspnId').value||'').trim();
        var yr=(document.getElementById('linkEspnSeason').value||'').trim();
        var swid=(document.getElementById('linkEspnSwid').value||'').trim(), s2=(document.getElementById('linkEspnS2').value||'').trim();
        var blobEl=document.getElementById('linkEspnBlob'), blob=(blobEl?blobEl.value:'').trim();
        if(blob&&(!swid||!s2)){ var bp=brLinkParseCookies(blob); swid=swid||bp.swid||blob; s2=s2||bp.espn_s2||blob; }
        if(!/^\d+$/.test(id)){ linkSetMsg('Enter a valid numeric League ID.','err'); return; }
        if(espnMethod==='email'){
          var email=(document.getElementById('linkEspnEmail').value||'').trim();
          if(!email||email.indexOf('@')<0){ linkSetMsg('Enter the email on your ESPN account.','err'); return; }
          var opened=window.brOpenEspnOtp&&window.brOpenEspnOtp({league_id:id,season:yr?Number(yr):null,email:email});
          if(opened){ linkSetMsg('',''); closeLinkModal(); } else { linkSetMsg('ESPN email sign-in is unavailable right now. Use Public or Private instead.','err'); }
          return;
        }
        if(!window._hasAccount){
          if(espnMethod==='private'){
            if(!swid||!s2){linkSetMsg('Enter SWID and ESPN_S2 before continuing with Google.','err');return;}
            linkSetMsg('Validating ESPN before Google sign-in…','');
            fetch('/api/link/espn/private/pending',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({league_id:id,season:yr?Number(yr):null,swid:swid,espn_s2:s2})})
              .then(function(r){return readEspnJson(r).then(function(d){return {ok:r.ok,d:d};});}).then(function(result){
                document.getElementById('linkEspnSwid').value='';document.getElementById('linkEspnS2').value='';(function(){var b=document.getElementById('linkEspnBlob');if(b)b.value='';var s=document.getElementById('linkEspnBlobStatus');if(s)s.textContent='';})();
                if(!result.ok||!result.d.ok){linkSetMsg(result.d.error||'Could not validate ESPN credentials.','err');return;}
                var pane=document.querySelector('.link-pane[data-lp="espn"]'),old=document.getElementById('linkEspnPrivateChoice');if(old)old.remove();
                var choice=document.createElement('div');choice.id='linkEspnPrivateChoice';choice.className='link-public-choice';
                choice.innerHTML='<button type="button" class="google-continue-btn" id="linkEspnPrivateGoogle"><span class="google-button-title">Continue with Google</span><span>Save your leagues &amp; settings, synced across devices</span><small>Free &middot; no password</small></button>'+
                  '<div class="link-choice-or">OR</div><button type="button" class="continue-without-account-btn" id="linkEspnPrivateGuest"><strong>Continue without account</strong><span>Quick view on this device &middot; nothing saved</span></button>';
                pane.appendChild(choice);
                document.getElementById('linkEspnPrivateGoogle').addEventListener('click',function(){location.href=result.d.auth_url;});
                document.getElementById('linkEspnPrivateGuest').addEventListener('click',function(){
                  fetch('/api/link/espn/private/guest',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({league_id:result.d.league_id,season:result.d.season})})
                    .then(readEspnJson).then(function(d){if(d.ok)location.href=d.redirect_url;else linkSetMsg(d.error||'Could not open private league.','err');});
                });
              }).catch(function(err){linkSetMsg(err&&err.message||'Network error.','err');});return;
          }
          linkSetMsg('Validating league before Google sign-in…','');
          fetch('/api/espn-validate-league?league_id='+encodeURIComponent(id)+(yr?'&season='+encodeURIComponent(yr):''))
            .then(function(r){return r.json();}).then(function(d){
              if(!d.ok){linkSetMsg(d.error||'Could not load that league.','err');return;}
              linkSetMsg('','');
              var pane=document.querySelector('.link-pane[data-lp="espn"]');
              var old=document.getElementById('linkEspnPublicChoice');if(old)old.remove();
              var teams=d.teams||[];
              var teamOpts=teams.map(function(t){
                var tid=String(t.team_id||t.id||'');
                var nm=String(t.name||('Team '+tid)).replace(/[<>&"]/g,'');
                return '<option value="'+tid.replace(/[<>&"]/g,'')+'">'+nm+'</option>';
              }).join('');
              var teamPick=teams.length
                ? '<label class="link-lb link-field" for="linkEspnTeam">Your team</label><select id="linkEspnTeam" class="link-inp link-full">'+teamOpts+'</select>'
                : '';
              var choice=document.createElement('div');choice.id='linkEspnPublicChoice';choice.className='link-public-choice';
              choice.innerHTML='<div class="link-item"><strong>'+esc(d.league.name||'ESPN League')+'</strong></div>'+teamPick+
                '<button type="button" class="google-continue-btn" id="linkEspnGoogle"><span class="google-button-title">Continue with Google</span><span>Save your leagues &amp; settings, synced across devices</span><small>Free &middot; no password</small></button>'+
                '<div class="link-choice-or">OR</div>'+
                '<button type="button" class="continue-without-account-btn" id="linkEspnGuest"><strong>Continue without account</strong><span>Quick view on this device &middot; nothing saved</span></button>';
              pane.appendChild(choice);
              function espnPickedTeam(){
                var sel=document.getElementById('linkEspnTeam');
                if(!sel) return {team_id:null,username:null};
                var opt=sel.options[sel.selectedIndex];
                return {team_id:sel.value||null, username:opt?(opt.textContent||'').trim():null};
              }
              document.getElementById('linkEspnGoogle').addEventListener('click',function(){
                this.disabled=true;this.textContent='Continuing…';
                var picked=espnPickedTeam();
                fetch('/api/link/pending',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(withCheckout({platform:'espn',league_id:id,season:d.league.season,name:d.league.name,team_id:picked.team_id,username:picked.username}))})
                  .then(function(r){return r.json();}).then(function(saved){if(saved.ok)location.href=saved.auth_url||'/auth/google';else linkSetMsg(saved.error||'Could not save league.','err');});
              });
              document.getElementById('linkEspnGuest').addEventListener('click',function(){
                var picked=espnPickedTeam();
                var go=function(){location.href='/espn/'+encodeURIComponent(d.league.season)+'/'+encodeURIComponent(id)+'/dashboard';};
                if(!picked.team_id&&!picked.username){go();return;}
                // Persist the ESPN team name so Scout / personalized tabs unlock.
                fetch('/api/quick-set-viewer',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({username:picked.username||picked.team_id,team_name:picked.username,roster_id:picked.team_id,platform:'espn',league_id:id,season:d.league.season})})
                  .then(function(){go();}).catch(function(){go();});
              });
            })
            .catch(function(){linkSetMsg('Network error.','err');});return;
        }
        if(espnMethod==='private'&&(!swid||!s2)){ linkSetMsg('SWID and ESPN_S2 are required for a private league.','err'); return; }
        var btn=document.getElementById('linkEspnConnect'), payload={league_id:id}; if(yr)payload.season=Number(yr);
        if(espnMethod==='private'){payload.swid=swid;payload.espn_s2=s2;} btn.disabled=true;btn.textContent='Connecting…';linkSetMsg('Validating with ESPN…','');
        fetch('/api/link/espn/'+espnMethod,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)}).then(readEspnJson).then(function(d){
          document.getElementById('linkEspnSwid').value='';document.getElementById('linkEspnS2').value='';(function(){var b=document.getElementById('linkEspnBlob');if(b)b.value='';var s=document.getElementById('linkEspnBlobStatus');if(s)s.textContent='';})();
          if(!d.ok){linkSetMsg(d.error||'Could not connect that league.','err');return;}
          linkSetMsg('League connected. Opening dashboard…','ok');location.href=d.redirect_url;
        }).catch(function(err){linkSetMsg(err&&err.message||'Network error.','err');}).finally(function(){btn.disabled=false;btn.textContent='Connect League';});
      };
      window.linkYahooPreview=function(){
        var id=(document.getElementById('linkYahooId').value||'').trim();
        var box=document.getElementById('linkYahooResult');
        if(!id){ linkSetMsg('Enter the Yahoo league ID.','err'); return; }
        linkSetMsg('Loading…',''); box.innerHTML='';
        fetch('/api/link/yahoo/preview?league_id='+encodeURIComponent(id)).then(function(r){
          return r.json().then(function(d){ return {status:r.status,d:d}; }); }).then(function(res){
          var d=res.d;
          if(res.status===401&&d.needs_oauth){
            var hint=d.error||'Connect Yahoo, then come back and try again.';
            var authBase=d.auth_url||'/auth/yahoo?next=/portfolio';
            var url=new URL(authBase, window.location.origin);
            if(!url.searchParams.get('next')) url.searchParams.set('next','/portfolio');
            if(window._hasAccount && !url.searchParams.get('league_id')) url.searchParams.set('league_id', id);
            var href=url.pathname+url.search;
            box.innerHTML='<a class="link-go" href="'+esc(href)+'">Connect Yahoo</a>'+
              '<div style="font-size:11px;color:var(--text-muted);margin-top:8px;">'+esc(hint)+'</div>';
            linkSetMsg('',''); return;
          }
          if(!d.ok){ linkSetMsg(d.error||'Could not load that league.','err'); return; }
          linkSetMsg('',''); renderTeamPick(box,'yahoo',d.league_id,d.season,d.name,d.teams||[],d.my_team_id);
        }).catch(function(){ linkSetMsg('Network error.','err'); });
      };
      window.linkMflPreview=function(){ linkMflConnect(); };
      var mflMethod='public';
      window.setMflMethod=function(method){
        mflMethod=(method==='private')?'private':'public';
        document.querySelectorAll('.mfl-method').forEach(function(b){
          var on=b.dataset.method===mflMethod; b.classList.toggle('active',on); b.setAttribute('aria-pressed',on?'true':'false');
        });
        var priv=document.getElementById('mflPrivateFields'); if(priv) priv.style.display=mflMethod==='private'?'block':'none';
        var help=document.getElementById('mflMethodHelp');
        if(help) help.textContent=mflMethod==='private'
          ?'Connect a private MFL league with a league APIKEY and/or official login cookie.'
          :'Use the League ID number from your public MyFantasyLeague URL.';
        var oldPub=document.getElementById('linkMflPublicChoice'); if(oldPub) oldPub.remove();
        var oldPriv=document.getElementById('linkMflPrivateChoice'); if(oldPriv) oldPriv.remove();
        linkSetMsg('','');
        var connectBtn=document.getElementById('linkMflConnect');
        if(connectBtn){
          var googleConnect=mflMethod==='private'&&!window._hasAccount;
          connectBtn.textContent=googleConnect?'Sign in with Google to Connect':'Connect League';
          connectBtn.classList.toggle('google-continue-btn',googleConnect);
        }
      };
      window.linkMflConnect=function(){
        var id=(document.getElementById('linkMflId').value||'').trim(), yr=(document.getElementById('linkMflSeason').value||'').trim();
        var box=document.getElementById('linkMflResult');
        if(!/^\d+$/.test(id)){linkSetMsg('Enter a valid numeric MFL League ID.','err');return;}
        if(mflMethod==='public'){
          if(!window._hasAccount){
            linkSetMsg('Validating league before Google sign-in…','');
            fetch('/api/link/mfl/preview?league_id='+encodeURIComponent(id)+(yr?'&season='+encodeURIComponent(yr):''))
              .then(function(r){return r.json();}).then(function(d){
                if(!d.ok){linkSetMsg(d.error||'Could not load that MFL league.','err');return;}
                linkSetMsg('','');
                var pane=document.querySelector('.link-pane[data-lp="mfl"]');
                var old=document.getElementById('linkMflPublicChoice'); if(old) old.remove();
                var choice=document.createElement('div'); choice.id='linkMflPublicChoice'; choice.className='link-public-choice';
                choice.innerHTML='<div class="link-item"><strong>'+esc(d.name||'MFL League')+'</strong></div>'+
                  '<button type="button" class="google-continue-btn" id="linkMflGoogle"><span class="google-button-title">Continue with Google</span><span>Save your leagues &amp; settings, synced across devices</span><small>Free &middot; no password</small></button>'+
                  '<div class="link-choice-or">OR</div>'+
                  '<button type="button" class="continue-without-account-btn" id="linkMflGuest"><strong>Continue without account</strong><span>Quick view on this device &middot; nothing saved</span></button>';
                pane.appendChild(choice);
                document.getElementById('linkMflGoogle').addEventListener('click',function(){
                  this.disabled=true; this.textContent='Continuing…';
                  fetch('/api/link/pending',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(withCheckout({platform:'mfl',league_id:d.league_id,season:d.season,name:d.name}))})
                    .then(function(r){return r.json();}).then(function(saved){if(saved.ok)location.href=saved.auth_url||'/auth/google';else linkSetMsg(saved.error||'Could not save league.','err');});
                });
                document.getElementById('linkMflGuest').addEventListener('click',function(){
                  location.href='/mfl/'+encodeURIComponent(d.season)+'/'+encodeURIComponent(d.league_id)+'/dashboard';
                });
              }).catch(function(){linkSetMsg('Network error.','err');});
            return;
          }
          linkSetMsg('Loading…','');box.innerHTML='';
          fetch('/api/link/mfl/preview?league_id='+encodeURIComponent(id)+(yr?'&season='+encodeURIComponent(yr):''))
            .then(function(r){return r.json();}).then(function(d){
              if(!d.ok){linkSetMsg(d.error||'Could not load that MFL league.','err');return;}
              linkSetMsg('','');renderTeamPick(box,'mfl',d.league_id,d.season,d.name,d.teams||[],null);
            }).catch(function(){linkSetMsg('Network error.','err');});
          return;
        }
        var payload={league_id:id}; if(yr) payload.season=Number(yr);
        var apikey=(document.getElementById('linkMflApikey').value||'').trim();
        var cookie=(document.getElementById('linkMflCookie').value||'').trim();
        var user=(document.getElementById('linkMflUser').value||'').trim();
        var pass=document.getElementById('linkMflPass').value||'';
        if(apikey) payload.apikey=apikey; if(cookie) payload.cookie=cookie;
        if(user) payload.username=user; if(pass) payload.password=pass;
        if(!payload.apikey && !payload.cookie && !(payload.username && payload.password)){
          linkSetMsg('Provide a league APIKEY, login cookie, or username + password.','err'); return;
        }
        if(!window._hasAccount){
          linkSetMsg('Validating MFL before Google sign-in…','');
          fetch('/api/link/mfl/private/pending',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)})
            .then(function(r){return r.json();}).then(function(d){
              if(!d.ok){linkSetMsg(d.error||'Could not validate private MFL league.','err');return;}
              var pane=document.querySelector('.link-pane[data-lp="mfl"]'),old=document.getElementById('linkMflPrivateChoice');if(old)old.remove();
              var choice=document.createElement('div');choice.id='linkMflPrivateChoice';choice.className='link-public-choice';
              choice.innerHTML='<button type="button" class="google-continue-btn" id="linkMflPrivateGoogle"><span class="google-button-title">Continue with Google</span><span>Save your leagues &amp; settings, synced across devices</span><small>Free &middot; no password</small></button>'+
                '<div class="link-choice-or">OR</div><button type="button" class="continue-without-account-btn" id="linkMflPrivateGuest"><strong>Continue without account</strong><span>Quick view on this device &middot; nothing saved</span></button>';
              pane.appendChild(choice);
              document.getElementById('linkMflPrivateGoogle').addEventListener('click',function(){location.href=d.auth_url||'/auth/google?intent=onboarding&next=/';});
              document.getElementById('linkMflPrivateGuest').addEventListener('click',function(){
                fetch('/api/link/mfl/private/guest',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({league_id:d.league_id,season:d.season})})
                  .then(function(r){return r.json();}).then(function(g){if(g.ok)location.href=g.redirect_url;else linkSetMsg(g.error||'Could not open private league.','err');});
              });
            }).catch(function(){linkSetMsg('Network error.','err');});
          return;
        }
        linkSetMsg('Connecting…','');
        fetch('/api/link/mfl/private',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)})
          .then(function(r){return r.json();}).then(function(d){
            if(!d.ok){linkSetMsg(d.error||'Could not connect that MFL league.','err');return;}
            linkSetMsg('League connected. Opening dashboard…','ok'); location.href=d.redirect_url;
          }).catch(function(){linkSetMsg('Network error.','err');});
      };
      var fleaMethod='public';
      window.setFleaMethod=function(method){
        fleaMethod=(method==='private')?'private':'public';
        document.querySelectorAll('.flea-method').forEach(function(b){
          var on=b.dataset.method===fleaMethod; b.classList.toggle('active',on); b.setAttribute('aria-pressed',on?'true':'false');
        });
        var priv=document.getElementById('fleaPrivateFields'); if(priv) priv.style.display=fleaMethod==='private'?'block':'none';
        var help=document.getElementById('fleaMethodHelp');
        if(help) help.textContent=fleaMethod==='private'
          ?'Connect a private Fleaflicker league with email sign-in or a login token.'
          :'Use the League ID from your public Fleaflicker URL.';
        var oldPub=document.getElementById('linkFleaPublicChoice'); if(oldPub) oldPub.remove();
        var oldPriv=document.getElementById('linkFleaPrivateChoice'); if(oldPriv) oldPriv.remove();
        linkSetMsg('','');
        var connectBtn=document.getElementById('linkFleaConnect');
        if(connectBtn){
          var googleConnect=fleaMethod==='private'&&!window._hasAccount;
          connectBtn.textContent=googleConnect?'Sign in with Google to Connect':'Connect League';
          connectBtn.classList.toggle('google-continue-btn',googleConnect);
        }
      };
      window.linkFleaConnect=function(){
        var id=(document.getElementById('linkFleaId').value||'').trim(), yr=(document.getElementById('linkFleaSeason').value||'').trim();
        var box=document.getElementById('linkFleaResult');
        if(!/^\d+$/.test(id)){linkSetMsg('Enter a valid numeric Fleaflicker League ID.','err');return;}
        if(fleaMethod==='public'){
          if(!window._hasAccount){
            linkSetMsg('Validating league before Google sign-in…','');
            fetch('/api/link/fleaflicker/preview?league_id='+encodeURIComponent(id)+(yr?'&season='+encodeURIComponent(yr):''))
              .then(function(r){return r.json();}).then(function(d){
                if(!d.ok){linkSetMsg(d.error||'Could not load that Fleaflicker league.','err');return;}
                linkSetMsg('','');
                var pane=document.querySelector('.link-pane[data-lp="fleaflicker"]');
                var old=document.getElementById('linkFleaPublicChoice'); if(old) old.remove();
                var choice=document.createElement('div'); choice.id='linkFleaPublicChoice'; choice.className='link-public-choice';
                choice.innerHTML='<div class="link-item"><strong>'+esc(d.name||'Fleaflicker League')+'</strong></div>'+
                  '<button type="button" class="google-continue-btn" id="linkFleaGoogle"><span class="google-button-title">Continue with Google</span><span>Save your leagues &amp; settings, synced across devices</span><small>Free &middot; no password</small></button>'+
                  '<div class="link-choice-or">OR</div>'+
                  '<button type="button" class="continue-without-account-btn" id="linkFleaGuest"><strong>Continue without account</strong><span>Quick view on this device &middot; nothing saved</span></button>';
                pane.appendChild(choice);
                document.getElementById('linkFleaGoogle').addEventListener('click',function(){
                  this.disabled=true; this.textContent='Continuing…';
                  fetch('/api/link/pending',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(withCheckout({platform:'fleaflicker',league_id:d.league_id,season:d.season,name:d.name}))})
                    .then(function(r){return r.json();}).then(function(saved){if(saved.ok)location.href=saved.auth_url||'/auth/google';else linkSetMsg(saved.error||'Could not save league.','err');});
                });
                document.getElementById('linkFleaGuest').addEventListener('click',function(){
                  location.href='/fleaflicker/'+encodeURIComponent(d.season)+'/'+encodeURIComponent(d.league_id)+'/dashboard';
                });
              }).catch(function(){linkSetMsg('Network error.','err');});
            return;
          }
          linkSetMsg('Loading…','');box.innerHTML='';
          fetch('/api/link/fleaflicker/preview?league_id='+encodeURIComponent(id)+(yr?'&season='+encodeURIComponent(yr):''))
            .then(function(r){return r.json();}).then(function(d){
              if(!d.ok){linkSetMsg(d.error||'Could not load that Fleaflicker league.','err');return;}
              linkSetMsg('','');renderTeamPick(box,'fleaflicker',d.league_id,d.season,d.name,d.teams||[],null);
            }).catch(function(){linkSetMsg('Network error.','err');});
          return;
        }
        var payload={league_id:id}; if(yr) payload.season=Number(yr);
        var email=(document.getElementById('linkFleaEmail').value||'').trim();
        var pass=document.getElementById('linkFleaPass').value||'';
        var token=(document.getElementById('linkFleaToken').value||'').trim();
        if(email) payload.email=email; if(pass) payload.password=pass; if(token) payload.token=token;
        if(!payload.token && !(payload.email && payload.password)){
          linkSetMsg('Provide email + password or a login token.','err'); return;
        }
        if(!window._hasAccount){
          linkSetMsg('Validating Fleaflicker before Google sign-in…','');
          fetch('/api/link/fleaflicker/private/pending',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)})
            .then(function(r){return r.json();}).then(function(d){
              if(!d.ok){linkSetMsg(d.error||'Could not validate private Fleaflicker league.','err');return;}
              var pane=document.querySelector('.link-pane[data-lp="fleaflicker"]'),old=document.getElementById('linkFleaPrivateChoice');if(old)old.remove();
              var choice=document.createElement('div');choice.id='linkFleaPrivateChoice';choice.className='link-public-choice';
              choice.innerHTML='<button type="button" class="google-continue-btn" id="linkFleaPrivateGoogle"><span class="google-button-title">Continue with Google</span><span>Save your leagues &amp; settings, synced across devices</span><small>Free &middot; no password</small></button>'+
                '<div class="link-choice-or">OR</div><button type="button" class="continue-without-account-btn" id="linkFleaPrivateGuest"><strong>Continue without account</strong><span>Quick view on this device &middot; nothing saved</span></button>';
              pane.appendChild(choice);
              document.getElementById('linkFleaPrivateGoogle').addEventListener('click',function(){location.href=d.auth_url||'/auth/google?intent=onboarding&next=/';});
              document.getElementById('linkFleaPrivateGuest').addEventListener('click',function(){
                fetch('/api/link/fleaflicker/private/guest',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({league_id:d.league_id,season:d.season})})
                  .then(function(r){return r.json();}).then(function(g){if(g.ok)location.href=g.redirect_url;else linkSetMsg(g.error||'Could not open private league.','err');});
              });
            }).catch(function(){linkSetMsg('Network error.','err');});
          return;
        }
        linkSetMsg('Connecting…','');
        fetch('/api/link/fleaflicker/private',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)})
          .then(function(r){return r.json();}).then(function(d){
            if(!d.ok){linkSetMsg(d.error||'Could not connect that Fleaflicker league.','err');return;}
            linkSetMsg('League connected. Opening dashboard…','ok'); location.href=d.redirect_url;
          }).catch(function(){linkSetMsg('Network error.','err');});
      };
    })();
    (function(){
      var m=/[?&]link_yahoo=([^&]+)/.exec(location.search);
      if(!m||!window.openLinkModal||!window.linkTab) return;
      var lid=decodeURIComponent(m[1]);
      window.openLinkModal();
      window.linkTab('yahoo');
      var inp=document.getElementById('linkYahooId');
      if(inp) inp.value=lid;
      if(window.linkYahooPreview) window.linkYahooPreview();
      if(history.replaceState) history.replaceState(null,'',location.pathname+location.hash);
    })();
    