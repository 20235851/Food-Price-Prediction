const page=document.body.dataset.page;let D,chart,cmp;
const $=id=>document.getElementById(id), aliases={
    product:['product','product_name','commodity','item','product_code'],
    date:['date','month','ds','period','forecast_date','target_date'],
    value:[
        'price',
        'median_price',
        'avg_price',
        'average_price',
        'value',
        'actual',
        'actual_price',
        'historical_price_ngn',
        'forecast',
        'forecast_price',
        'predicted_price',
        'predicted_price_ngn',
        'yhat'
    ],
    model:['model','best_model','selected_model','model_name'],
    mae:['average_mae','avg_mae','mean_mae','mae']
};
function get(r,keys){let k=Object.keys(r||{}).find(x=>keys.includes(x.toLowerCase().replaceAll(' ','_')));return k?r[k]:null}function prod(r){return String(get(r,aliases.product)||'')}function n(v){
    if(v===null || v===undefined || String(v).trim()===''){
        return null;
    }

    let x=Number(String(v).replaceAll(',',''));

    return Number.isFinite(x)?x:null;
}function fmt(v){return v==null?'—':Number(v).toLocaleString(undefined,{maximumFractionDigits:2})}function date(v){let d=new Date(v);return isNaN(d)?String(v||''):d.toLocaleDateString(undefined,{month:'short',year:'numeric'})}function list(k,p){return(D[k]||[]).filter(r=>!p||prod(r)===p)}function empty(id,on){$(id)?.classList.toggle('hidden',!on)}function select(id,all=false){let e=$(id);if(!e)return;e.innerHTML=(all?'<option value="">All products</option>':'<option value="">Select product</option>')+D.products.map(p=>`<option>${p}</option>`).join('')}
function options(){return{responsive:true,maintainAspectRatio:false,interaction:{mode:'index',intersect:false},plugins:{legend:{display:false}},scales:{x:{grid:{display:false},ticks:{maxTicksLimit:9,color:'#9aa3b1',font:{size:9}}},y:{grid:{color:'#edf0f5'},ticks:{color:'#9aa3b1',font:{size:9}}}}}}
function historyChart(selectId,canvasId,emptyId){let p=$(selectId).value,rows=list('history',p).map(r=>({d:get(r,aliases.date),v:n(get(r,aliases.value))})).filter(x=>x.d&&x.v!==null).sort((a,b)=>new Date(a.d)-new Date(b.d));empty(emptyId,!rows.length);if(!rows.length)return;if(chart)chart.destroy();chart=new Chart($(canvasId),{type:'line',data:{labels:rows.map(x=>date(x.d)),datasets:[{label:p,data:rows.map(x=>x.v),borderColor:'#5873db',backgroundColor:'rgba(88,115,219,.1)',fill:true,pointRadius:0,tension:.25,borderWidth:2}]},options:options()});return rows}
function overview(){ $('productsCount').textContent=D.products.length;$('successCount').textContent=D.products.length;select('overviewProduct');let groups={};D.ranking.forEach(r=>{let p=prod(r),m=get(r,aliases.model),mae=n(get(r,aliases.mae));if(p&&(!groups[p]||mae<groups[p].mae))groups[p]={m,mae}});$('winners').innerHTML=Object.entries(groups).map(([p,x])=>`<div class="winner"><div>${p}<small>${x.m||'—'}</small></div><b>${fmt(x.mae)}</b></div>`).join('')||'<p class="muted">Ranking report not available.</p>';$('fileStatus').innerHTML=Object.entries(D.files).map(([k,v])=>`<div><b>${k.toUpperCase()}</b><br><span class="${v?'yes':'no'}">${v?'● Available':'○ Missing'}</span></div>`).join('');$('overviewProduct').onchange=()=>historyChart('overviewProduct','overviewChart','overviewEmpty');if(D.products.length){$('overviewProduct').value=D.products[0];historyChart('overviewProduct','overviewChart','overviewEmpty')}}
function analysis(){select('analysisProduct');$('analysisProduct').onchange=()=>{let r=historyChart('analysisProduct','analysisChart','analysisEmpty')||[],v=r.map(x=>x.v);$('historySummary').innerHTML=v.length?`Observations: <b>${v.length}</b>　 Minimum: <b>${fmt(Math.min(...v))}</b>　 Maximum: <b>${fmt(Math.max(...v))}</b>　 Latest: <b>${fmt(v.at(-1))}</b>`:''}}
function forecast(){select('forecastProduct');$('forecastProduct').onchange=drawForecast;if(D.products.length){$('forecastProduct').value=D.products[0];drawForecast()}}
function drawForecast(){let p=$('forecastProduct').value,h=list('history',p).map(r=>({d:get(r,aliases.date),v:n(get(r,aliases.value))})).filter(x=>x.d&&x.v!==null).sort((a,b)=>new Date(a.d)-new Date(b.d)),f=list('forecast',p).map(r=>({d:get(r,aliases.date),v:n(get(r,aliases.value)),m:get(r,aliases.model)})).filter(x=>x.d&&x.v!==null).sort((a,b)=>new Date(a.d)-new Date(b.d));empty('forecastEmpty',!h.length&&!f.length);if(chart)chart.destroy();if(!h.length&&!f.length)return;let all=[...h,...f];chart=new Chart($('forecastChart'),{type:'line',data:{labels:all.map(x=>date(x.d)),datasets:[{label:'Historical',data:all.map((x,i)=>i<h.length?x.v:null),borderColor:'#5873db',pointRadius:0,tension:.2},{label:'Forecast',data:all.map((x,i)=>i>=h.length?x.v:null),borderColor:'#e69b55',borderDash:[6,5],pointRadius:2,tension:.2}]},options:{...options(),plugins:{legend:{display:true}}}});$('forecastTable').innerHTML=f.map(x=>`<tr><td>${date(x.d)}</td><td>${fmt(x.v)}</td><td>${x.m||'—'}</td></tr>`).join('')||'<tr><td colspan="3">No forecast values found for this product.</td></tr>'}
function performance(){select('performanceProduct',true);let render=()=>{let p=$('performanceProduct').value,r=list('ranking',p);if(!r.length)r=list('validation',p);r=r.map(x=>({p:prod(x),m:get(x,aliases.model),v:n(get(x,aliases.mae))})).filter(x=>x.p&&x.m).sort((a,b)=>(a.v??Infinity)-(b.v??Infinity));$('performanceTable').innerHTML=r.map((x,i)=>`<tr><td>${x.p}</td><td>${x.m}</td><td>${fmt(x.v)}</td><td>${i+1}</td></tr>`).join('')||'<tr><td colspan="4">No ranking data detected.</td></tr>'};$('performanceProduct').onchange=render;render()}
function comparison(){let el=$('choices');el.innerHTML=D.products.map((p,i)=>`<button class="choice ${i<2?'selected':''}" data-p="${p}">${p}</button>`).join('');el.onclick=e=>{let b=e.target.closest('[data-p]');if(b){b.classList.toggle('selected');drawCompare()}};drawCompare()}
function drawCompare(){let chosen=[...document.querySelectorAll('.choice.selected')].map(x=>x.dataset.p),sets=[];chosen.forEach((p,i)=>{let r=list('history',p).map(x=>({d:get(x,aliases.date),v:n(get(x,aliases.value))})).filter(x=>x.d&&x.v!==null).sort((a,b)=>new Date(a.d)-new Date(b.d));if(r.length)sets.push({label:p,data:r.map(x=>x.v),borderColor:['#5873db','#e69b55','#1b9b75','#916bd0','#d36e83'][i%5],pointRadius:0,tension:.2})});empty('comparisonEmpty',!sets.length);if(cmp)cmp.destroy();if(sets.length)cmp=new Chart($('comparisonChart'),{type:'line',data:{labels:(list('history',chosen[0])[0]||{}).dates||sets[0].data.map((_,i)=>i+1),datasets:sets},options:{...options(),plugins:{legend:{display:true}}}})}
function reports(){let names={forecast:['all_products_24_month_forecasts.csv','24-month forecasts'],ranking:['all_products_model_ranking.csv','Model ranking'],validation:['all_products_rolling_validation.csv','Rolling validation'],history:['all_products_monthly_history.csv','Monthly history'],status:['all_products_run_status.csv','Run status']};$('reportsList').innerHTML=Object.entries(names).map(([k,[f,label]])=>`<div class="report"><div><b>${label}</b><small>${f}</small></div>${D.files[k]?`<a href="/download/${f}">Download CSV ↓</a>`:'<small>File not found</small>'}</div>`).join('')}
async function start(){try{let r=await fetch('/api/dashboard');D=await r.json();if(!D.available){$('notice').classList.remove('hidden');$('notice').textContent='No generated report CSVs were found. Copy the all_products_*.csv files from your forecasting run into this project reports/ folder, then refresh.'}if(page==='overview')overview();if(page==='analysis')analysis();if(page==='forecast')forecast();if(page==='performance')performance();if(page==='comparison')comparison();if(page==='reports')reports()}catch(e){$('notice').classList.remove('hidden');$('notice').textContent='Unable to load dashboard data. Check that Flask is running.'}}
$('menu')?.addEventListener('click',()=>$('sidebar').classList.toggle('open'));start();
