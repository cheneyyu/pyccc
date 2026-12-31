// Each curve is a contribution returned by CCCResult.trace() in build_docs_artwork.py.
import {readFileSync, writeFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
const out = fileURLToPath(new URL('../docs/_static/', import.meta.url));
const data = JSON.parse(readFileSync(0, 'utf8'));
const receptors = ['CD74_CD44', 'CD74_CXCR4'];
const colours = ['#65c4b6','#ffab80'];
const ink = '#102f3c';
const fix = x => Number(x.toFixed(2));
const xy = (x,y) => fix(x)+','+fix(y);
const text = (x,y,t,size=21,weight=400,anchor='middle',colour=ink) =>
  `<text x="${x}" y="${y}" fill="${colour}" font-size="${size}" font-weight="${weight}" text-anchor="${anchor}">${t}</text>`;
const svg=(w,h,body,title,desc)=>`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" font-family="Arial,Helvetica,sans-serif" role="img" aria-labelledby="title description"><title id="title">${title}</title><desc id="description">${desc}</desc>${body}</svg>\n`;
let state=15472;
const rnd=()=>((state=state*16807%2147483647)-1)/2147483646;
const circle=(x,y,r,c,opacity=1)=>`<circle cx="${fix(x)}" cy="${fix(y)}" r="${fix(r)}" fill="${c}" opacity="${fix(opacity)}"/>`;
const tau=2*Math.PI;
// The cell drawings are illustrative. Only band widths and printed scores encode measurements.
function cell(id,x,y,r,type) {
  const mono=type==='m', b=type==='b';
  const [edge,body,core,accent] = mono ? ['#4b6991','#a9c5e2','#415c88','#253c6f'] :
    b ? ['#60649b','#bbb9df','#655d99','#413876'] : ['#216c75','#86ccca','#206a76','#144559'];
  const points=[];
  for(let j=0;j<100;j++){
    const a=j*tau/100, radius=r*(1+.021*Math.sin(a*6)+.015*Math.cos(9*a)+.030*(rnd()-.5));
    points.push(xy(radius*Math.cos(a),radius*Math.sin(a)));
  }
  const border='M'+points.join(' L')+'Z';
  const nucleus=mono?'M-30 -33 C-6 -55 38 -41 39 -12 C41 8 15 9 12 -6 C7 -22 -9 -16 -10 -4 C-11 12 13 13 17 26 C24 51 -11 48 -32 27 C-49 11 -52 -15 -30 -33Z':
    b?'M-38 -19 C-26 -52 23 -51 40 -18 C54 9 33 41 7 44 C-24 49 -52 17 -38 -19Z':
    'M-38 -17 C-31 -43 -4 -45 12 -32 C25 -21 42 -25 40 -1 C39 22 23 42 -3 39 C-34 36 -48 10 -38 -17Z';
  const grad=(key,a,z)=>`<radialGradient id="${id+key}" cx="36%" cy="27%" r="76%"><stop stop-color="${a}"/><stop offset="1" stop-color="${z}"/></radialGradient>`;
  let s=`<g transform="translate(${x} ${y})"><defs>${grad('cyto','#f5fcfa',body)}${grad('core',core,accent)}<clipPath id="${id}clip"><path d="${nucleus}"/></clipPath></defs>`;
  s+=`<path d="${border}" transform="scale(1.08)" fill="${body}" opacity=".3"/><path d="${border}" fill="url(#${id}cyto)" stroke="${edge}" stroke-width="1.85"/><path d="${border}" transform="scale(.94)" fill="none" stroke="white" stroke-opacity=".8" stroke-width="2.1"/>`;
  for(let j=0;j<140;j++){
    const a=rnd()*tau,rr=r*(.20+.68*Math.sqrt(rnd()));
    s+=circle(rr*Math.cos(a),rr*Math.sin(a),rnd()*2+.33,j%4?core:'#fff',.23+.32*rnd());
  }
  for (let j=0;j<10;j++){
    s+=`<ellipse transform="rotate(${fix(j*36+10)}) translate(${r*.78} 0) rotate(37)" rx="2.2" ry="5.2" fill="none" stroke="${edge}" stroke-width="1.4" opacity=".62"/>`;
  }
  s+=`<path d="${nucleus}" fill="url(#${id}core)" stroke="${accent}" stroke-width="1.4"/><g clip-path="url(#${id}clip)">`;
  for(let j=0;j<190;j++)s+=circle(rnd()*94-47,rnd()*94-47,.35+rnd()*3.6,j%3?body:'#fff',rnd()*.18);
  for(let j=0;j<10;j++)s+=circle(rnd()*80-40,rnd()*80-40,2+rnd()*4,accent,.38);
  s+='</g></g>';
  return s;
}
function diagram(){
  let s='';

  for (const [i,key] of ['Monocyte','B'].entries()) {
    const a=data[key],total=receptors.reduce((v,k)=>v+a[k],0);
    if (total.toFixed(3)!=="1.167" || receptors.some((k,j)=>a[k].toFixed(3)!==(i===j?"0.667":"0.500"))) throw Error("Update MIF captions for changed input");

    const cy=i===0?107:321, H=total*60;
    let y=cy-H/2, y0=i===0?208-H:220;
    for(const [j,k] of receptors.entries()){
      const h=a[k]*60;
      const a0=214+(y0-214)*.69, a1=a0+h*.69;
      const path=`M102 ${a0} C200 ${a0} 189 ${y} 288 ${y} H580 V${y+h} H288 C189 ${y+h} 200 ${a1} 102 ${a1}Z`;
      s+=`<g class="ribbon route-${j}"><path d="${path}" fill="${colours[j]}" stroke="#fff" stroke-width="1.5"/>`;
      s+=text(293,y+h/2+6.4,k.replace('_','–'),18,400,'start');
      s+=text(469,y+h/2+6.4,a[k].toFixed(3),19,700,'end');
      s+=`<path d="M488 ${y+h/2-4}l5 4-5 4" fill="none" stroke="${ink}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></g>`;
      y+=h;y0+=h;
    }
  }
  s+=cell('sender',89,214,64,'t')+cell('mono',571,107,66,'m')+cell('bcell',571,321,57,'b');
  s+=text(89,121,'T cell',24,700)+text(89,316,'MIF',22);
  s+=text(571,22,'Monocyte',23,700)+text(571,418,'B cell',23,700);
  return s;
}
const art=diagram();
const title="MIF scores from a T cell to two receivers";
const desc="Synthetic data. Both communication scores are 1.167. CD74–CD44 contributes 0.667 for monocytes and 0.500 for B cells. CD74–CXCR4 contributes 0.500 and 0.667 respectively.";
writeFileSync(out+'mif.svg',svg(660,432,art,title,desc));
const symbol='<g fill="none" stroke-width="7" stroke-linecap="round"><path d="M11 24C25 24 23 9 38 9" stroke="#229488"/><path d="M11 24C25 24 23 39 38 39" stroke="#e8794f"/></g>'+circle(10,24,8,ink)+circle(39,9,7,'#229488')+circle(39,39,7,'#e8794f');
writeFileSync(out+'icon.svg',svg(49,49,symbol,"pyCCC","Two paths from a shared sender."));
const cover='<rect width="1180" height="460" fill="#f7fbfa" rx="18"/><g transform="translate(40 104) scale(1.35)">'+symbol+'</g>'+
text(125,161,'pyCCC',70,700,'start')+text(44,231,'Cell–cell communication',37,400,'start')+text(44,278,'in AnnData',37,400,'start')+
text(45,352,'1.0   /   Python',22,400,'start')+'<g transform="translate(497 18) scale(.97)">'+art+'</g>';
writeFileSync(out+'cover.svg',svg(1180,460,cover,'pyCCC 1.0. '+title,desc));
