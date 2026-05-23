
'use strict';
const PptxGenJS = require('pptxgenjs');
const fs = require('fs');
const path = require('path');

const prs = new PptxGenJS();
prs.layout = 'LAYOUT_WIDE';
prs.author  = 'Pneumonia Detection Project';
prs.subject = 'Pneumonia Detection using Chest X-ray Images with Deep Learning and Explainable AI';

// ─── THEME ───────────────────────────────────────────────────────────────────
const C = {
  bg      : '0D1117',
  panel   : '161B22',
  accent  : '4DABF7',
  green   : '51CF66',
  red     : 'FF6B6B',
  yellow  : 'FFD43B',
  white   : 'FFFFFF',
  gray    : '8B949E',
  border  : '30363D',
};

const FONT = 'Calibri';
const RES  = path.join(__dirname, 'results');

// ─── HELPERS ─────────────────────────────────────────────────────────────────
function imgExists(name) {
  const p = path.join(RES, name);
  return fs.existsSync(p) ? p : null;
}

function addBg(slide) {
  slide.background = { color: C.bg };
}

function hdr(slide, title, sub) {
  slide.addShape(prs.ShapeType.rect, { x: 0, y: 0, w: '100%', h: 1.1, fill: { color: C.panel } });
  slide.addShape(prs.ShapeType.rect, { x: 0, y: 1.05, w: '100%', h: 0.05, fill: { color: C.accent } });
  slide.addText(title, { x: 0.3, y: 0.1, w: 9, h: 0.65, fontSize: 22, bold: true, color: C.white, fontFace: FONT });
  if (sub) slide.addText(sub, { x: 0.3, y: 0.72, w: 9, h: 0.3, fontSize: 11, color: C.accent, fontFace: FONT });
}

function box(slide, x, y, w, h, text, opts={}) {
  slide.addShape(prs.ShapeType.rect, { x, y, w, h, fill: { color: opts.fill||C.panel }, line: { color: opts.border||C.border, pt: 1 } });
  slide.addText(text, { x: x+0.1, y: y+0.05, w: w-0.2, h: h-0.1, fontSize: opts.fs||11, color: opts.color||C.white, fontFace: FONT, wrap: true, valign: 'middle', align: opts.align||'left', bold: opts.bold });
}

function bullet(slide, items, x, y, w, fs=11) {
  const lines = items.map(t => ({ text: t, options: { bullet: { type: 'bullet', indent: 15 }, paraSpaceAfter: 6 } }));
  slide.addText(lines, { x, y, w, h: 4, fontSize: fs, color: C.white, fontFace: FONT, wrap: true });
}

// ═══════════════════════════════════════════════════════════════════
//  SLIDE 1 – TITLE
// ═══════════════════════════════════════════════════════════════════
{
  const sl = prs.addSlide();
  addBg(sl);

  // gradient top bar
  sl.addShape(prs.ShapeType.rect, { x:0, y:0, w:'100%', h:2.8, fill:{ color:'0F1B2D' } });
  sl.addShape(prs.ShapeType.rect, { x:0, y:2.8, w:'100%', h:0.06, fill:{ color:C.accent } });

  // lung icon placeholder circle
  sl.addShape(prs.ShapeType.ellipse, { x:0.3, y:0.25, w:1.4, h:1.4, fill:{ color:'1A2940' }, line:{ color:C.accent, pt:2 } });
  sl.addText('🫁', { x:0.3, y:0.3, w:1.4, h:1.3, fontSize:40, align:'center' });

  sl.addText('Pneumonia Detection using\nChest X-ray Images', {
    x:1.9, y:0.2, w:9.8, h:1.2, fontSize:30, bold:true, color:C.white, fontFace:FONT, align:'left',
  });
  sl.addText('with Deep Learning and Explainable AI', {
    x:1.9, y:1.35, w:9.8, h:0.5, fontSize:20, color:C.accent, fontFace:FONT, align:'left',
  });
  sl.addShape(prs.ShapeType.rect, { x:1.9, y:1.9, w:8, h:0.04, fill:{ color:C.border } });

  // Info grid
  const info = [
    ['🎓 Student', 'Hariharan S'],
    ['📚 Subject', 'Image Processing (Final Year B.E.)'],
    ['🏫 College', 'Engineering College'],
    ['👨‍🏫 Guide', 'Project Guide'],
  ];
  info.forEach(([lbl, val], i) => {
    const col = i < 2 ? 0 : 1;
    const row = i % 2;
    const x = 1.9 + col*5.6;
    const y = 2.05 + row*0.55;
    sl.addText(lbl + '  ', { x, y, w:1.6, h:0.45, fontSize:10, color:C.gray, fontFace:FONT });
    sl.addText(val, { x: x+1.5, y, w:4, h:0.45, fontSize:11, color:C.white, fontFace:FONT, bold:true });
  });

  // Tags
  const tags = ['ResNet50V2', 'Transfer Learning', 'CLAHE + Sobel', 'Grad-CAM XAI', 'Streamlit UI'];
  tags.forEach((t, i) => {
    sl.addShape(prs.ShapeType.roundRect, { x: 0.3+i*2.35, y:3.2, w:2.2, h:0.4, fill:{ color:'1A2940' }, line:{ color:C.accent, pt:1 }, rectRadius:0.1 });
    sl.addText(t, { x:0.3+i*2.35, y:3.22, w:2.2, h:0.36, fontSize:10, color:C.accent, fontFace:FONT, align:'center' });
  });

  sl.addText('Final Year Engineering Project  ·  Image Processing', { x:0, y:3.75, w:'100%', h:0.3, fontSize:9, color:C.gray, fontFace:FONT, align:'center' });
}

// ═══════════════════════════════════════════════════════════════════
//  SLIDE 2 – INTRODUCTION
// ═══════════════════════════════════════════════════════════════════
{
  const sl = prs.addSlide();
  addBg(sl);
  hdr(sl, 'Introduction', 'Pneumonia · Chest X-rays · Need for AI');

  // Left column: what is pneumonia
  sl.addShape(prs.ShapeType.rect, { x:0.3, y:1.2, w:5.6, h:2.5, fill:{ color:C.panel }, line:{ color:C.border, pt:1 } });
  sl.addText('What is Pneumonia?', { x:0.4, y:1.25, w:5.4, h:0.4, fontSize:13, bold:true, color:C.accent, fontFace:FONT });
  bullet(sl, [
    'Acute respiratory infection affecting the lungs',
    'Air sacs fill with fluid or pus → breathing difficulty',
    'Caused by bacteria, viruses or fungi',
    '2.5 million deaths annually worldwide',
    'Leading cause of death in children under 5',
  ], 0.35, 1.65, 5.45, 10.5);

  // Right column: why X-ray + AI
  sl.addShape(prs.ShapeType.rect, { x:6.1, y:1.2, w:5.6, h:2.5, fill:{ color:C.panel }, line:{ color:C.border, pt:1 } });
  sl.addText('Why Chest X-rays + AI?', { x:6.2, y:1.25, w:5.4, h:0.4, fontSize:13, bold:true, color:C.green, fontFace:FONT });
  bullet(sl, [
    'Chest X-ray: primary & most cost-effective diagnostic tool',
    'Manual reading is time-consuming and error-prone',
    'Shortage of trained radiologists in rural areas',
    'AI enables fast, consistent and scalable screening',
    'Deep learning achieves radiologist-level accuracy',
  ], 6.15, 1.65, 5.45, 10.5);

  // Bottom stat boxes
  const stats = [
    ['150M+', 'Children affected\nglobally / year', C.red],
    ['91%', 'Model Accuracy\nachieved', C.green],
    ['95.9%', 'Recall on\npneumonia class', C.accent],
    ['94.5%', 'AUC-ROC\nscore', C.yellow],
  ];
  stats.forEach(([val, lbl, col], i) => {
    const x = 0.3 + i*3.0;
    sl.addShape(prs.ShapeType.rect, { x, y:3.85, w:2.7, h:0.85, fill:{ color:'0F1B2D' }, line:{ color:col, pt:2 } });
    sl.addText(val, { x, y:3.88, w:2.7, h:0.45, fontSize:20, bold:true, color:col, fontFace:FONT, align:'center' });
    sl.addText(lbl, { x, y:4.3, w:2.7, h:0.35, fontSize:8.5, color:C.gray, fontFace:FONT, align:'center' });
  });
}

// ═══════════════════════════════════════════════════════════════════
//  SLIDE 3 – PROBLEM STATEMENT & OBJECTIVES
// ═══════════════════════════════════════════════════════════════════
{
  const sl = prs.addSlide();
  addBg(sl);
  hdr(sl, 'Problem Statement & Objectives', 'Challenges in automated pneumonia diagnosis');

  // Problems
  sl.addText('🔴 Challenges', { x:0.3, y:1.2, w:5.6, h:0.4, fontSize:13, bold:true, color:C.red, fontFace:FONT });
  const problems = [
    ['Low Contrast', 'X-rays have poor inherent contrast; pneumonia regions blend with healthy tissue'],
    ['Noise & Artifacts', 'Sensor noise and compression degrade diagnostic quality'],
    ['Ambiguity', 'Overlapping opacities between pneumonia types make classification hard'],
    ['Black-box AI', 'Deep learning models lack interpretability for clinical trust'],
    ['Class Imbalance', 'Pneumonia cases dominate datasets leading to biased models'],
  ];
  problems.forEach(([title, desc], i) => {
    const y = 1.65 + i*0.47;
    sl.addShape(prs.ShapeType.rect, { x:0.3, y, w:5.6, h:0.43, fill:{ color:C.panel }, line:{ color:C.red, pt:1 } });
    sl.addText([
      { text: title+': ', options: { bold:true, color:C.red } },
      { text: desc, options: { color:C.white } }
    ], { x:0.4, y: y+0.04, w:5.4, h:0.36, fontSize:9.5, fontFace:FONT });
  });

  // Objectives
  sl.addText('🎯 Project Objectives', { x:6.1, y:1.2, w:5.6, h:0.4, fontSize:13, bold:true, color:C.green, fontFace:FONT });
  const objs = [
    'Design a robust 8-stage image preprocessing pipeline',
    'Implement ResNet50V2 with 2-phase transfer learning',
    'Achieve >90% accuracy and >95% recall',
    'Integrate Grad-CAM for explainable AI predictions',
    'Deploy real-time Streamlit web application',
    'Enable threshold-optimized clinical decision support',
  ];
  objs.forEach((o, i) => {
    const y = 1.65 + i*0.47;
    sl.addShape(prs.ShapeType.rect, { x:6.1, y, w:5.6, h:0.43, fill:{ color:C.panel }, line:{ color:C.green, pt:1 } });
    sl.addShape(prs.ShapeType.ellipse, { x:6.15, y: y+0.1, w:0.22, h:0.22, fill:{ color:C.green } });
    sl.addText(String(i+1), { x:6.15, y: y+0.1, w:0.22, h:0.22, fontSize:8, color:C.bg, fontFace:FONT, align:'center', bold:true });
    sl.addText(o, { x:6.45, y: y+0.06, w:5.15, h:0.32, fontSize:9.5, color:C.white, fontFace:FONT });
  });
}

// ═══════════════════════════════════════════════════════════════════
//  SLIDE 4 – DATASET
// ═══════════════════════════════════════════════════════════════════
{
  const sl = prs.addSlide();
  addBg(sl);
  hdr(sl, 'Dataset Used', 'Kaggle Chest X-Ray Images (Pneumonia) — Kermany et al.');

  // Dataset info boxes
  const dinfo = [
    ['Source', 'Kaggle / Guangzhou Women and\nChildren Medical Center', C.accent],
    ['Total Images', '5,863 JPEG X-ray images', C.green],
    ['Classes', 'NORMAL vs PNEUMONIA\n(bacterial + viral)', C.yellow],
    ['Image Size', 'Variable → resized to 224×224\nfor CNN input', C.red],
  ];
  dinfo.forEach(([lbl, val, col], i) => {
    const x = 0.3 + (i%2)*5.9;
    const y = 1.2 + Math.floor(i/2)*1.1;
    sl.addShape(prs.ShapeType.rect, { x, y, w:5.6, h:1.0, fill:{ color:C.panel }, line:{ color:col, pt:2 } });
    sl.addText(lbl, { x: x+0.15, y: y+0.08, w:5.3, h:0.3, fontSize:10, color:col, fontFace:FONT, bold:true });
    sl.addText(val, { x: x+0.15, y: y+0.38, w:5.3, h:0.55, fontSize:11, color:C.white, fontFace:FONT });
  });

  // Split table
  sl.addShape(prs.ShapeType.rect, { x:0.3, y:3.45, w:7.2, h:1.2, fill:{ color:C.panel }, line:{ color:C.border, pt:1 } });
  sl.addText('Dataset Split', { x:0.4, y:3.5, w:3, h:0.3, fontSize:12, bold:true, color:C.accent, fontFace:FONT });
  const rows = [['Split','NORMAL','PNEUMONIA','Total'],['Train','1,341','3,875','5,216'],['Validation','8','8','16'],['Test','234','390','624']];
  rows.forEach((r, ri) => {
    r.forEach((cell, ci) => {
      const cx = 0.35 + ci*1.75;
      const cy = 3.83 + ri*0.22;
      const isBold = ri===0;
      const col = ri===0 ? C.accent : (ci===0 ? C.gray : C.white);
      sl.addText(cell, { x:cx, y:cy, w:1.7, h:0.2, fontSize:9.5, color:col, fontFace:FONT, bold:isBold });
    });
  });

  // Chart image
  const chartImg = imgExists('class_distribution.png');
  if (chartImg) {
    sl.addImage({ path: chartImg, x:7.7, y:3.35, w:3.9, h:1.4 });
    sl.addText('Class Distribution', { x:7.7, y:4.75, w:3.9, h:0.25, fontSize:8, color:C.gray, fontFace:FONT, align:'center' });
  }

  // Sample grid
  const sampleImg = imgExists('sample_batch.png');
  if (sampleImg) {
    sl.addImage({ path: sampleImg, x:0.3, y:4.72, w:11.4, h:0.0 }); // hidden if no space
  }
}

// ═══════════════════════════════════════════════════════════════════
//  SLIDE 5 – OVERALL WORKFLOW
// ═══════════════════════════════════════════════════════════════════
{
  const sl = prs.addSlide();
  addBg(sl);
  hdr(sl, 'Overall System Workflow', 'End-to-end pipeline from input X-ray to clinical output');

  const steps = [
    { icon:'📁', title:'Input\nX-Ray', sub:'JPEG/PNG\nChest Image', col:C.gray },
    { icon:'⚙️', title:'8-Stage IP\nPipeline', sub:'CLAHE·Median\nOtsu·Morphology\nSobel', col:C.accent },
    { icon:'🧠', title:'ResNet50V2\nCNN', sub:'Transfer Learning\n2-Phase Training', col:C.yellow },
    { icon:'📊', title:'Prediction\n& Metrics', sub:'Sigmoid Output\nThreshold=0.94', col:C.green },
    { icon:'🔥', title:'Grad-CAM\nXAI', sub:'Heatmap\nOverlay', col:C.red },
    { icon:'🖥️', title:'Streamlit\nWeb App', sub:'Real-time UI\nDeployment', col:'A855F7' },
  ];

  steps.forEach((s, i) => {
    const x = 0.2 + i*2.0;
    sl.addShape(prs.ShapeType.rect, { x, y:1.4, w:1.8, h:1.6, fill:{ color:C.panel }, line:{ color:s.col, pt:2 } });
    sl.addText(s.icon, { x, y:1.45, w:1.8, h:0.55, fontSize:24, fontFace:FONT, align:'center' });
    sl.addText(s.title, { x, y:1.95, w:1.8, h:0.5, fontSize:10, bold:true, color:s.col, fontFace:FONT, align:'center' });
    sl.addText(s.sub, { x, y:2.42, w:1.8, h:0.55, fontSize:7.5, color:C.gray, fontFace:FONT, align:'center' });
    if (i < steps.length-1) {
      sl.addShape(prs.ShapeType.rect, { x: x+1.82, y:2.15, w:0.16, h:0.12, fill:{ color:C.accent } });
    }
  });

  // Pipeline image
  const ppImg = imgExists('pipeline_PNEUMONIA.png');
  const pnImg = imgExists('pipeline_NORMAL.png');
  if (ppImg) {
    sl.addImage({ path: ppImg, x:0.3, y:3.2, w:5.8, h:1.45 });
    sl.addText('Pneumonia Sample Pipeline', { x:0.3, y:4.65, w:5.8, h:0.25, fontSize:8, color:C.gray, fontFace:FONT, align:'center' });
  }
  if (pnImg) {
    sl.addImage({ path: pnImg, x:6.3, y:3.2, w:5.4, h:1.45 });
    sl.addText('Normal Sample Pipeline', { x:6.3, y:4.65, w:5.4, h:0.25, fontSize:8, color:C.gray, fontFace:FONT, align:'center' });
  }
}

// ═══════════════════════════════════════════════════════════════════
//  SLIDE 6 – IMAGE PREPROCESSING PIPELINE
// ═══════════════════════════════════════════════════════════════════
{
  const sl = prs.addSlide();
  addBg(sl);
  hdr(sl, 'Image Preprocessing Pipeline', 'Before → After comparisons for each IP stage');

  const preImg = imgExists('preprocessing_summary.png');
  if (preImg) {
    sl.addImage({ path: preImg, x:0.2, y:1.15, w:11.7, h:2.9 });
    sl.addText('Complete 8-Stage Preprocessing Pipeline — Before vs After', { x:0.2, y:4.05, w:11.7, h:0.25, fontSize:9, color:C.gray, fontFace:FONT, align:'center' });
  }

  const stages = [
    ['① Grayscale', 'BGR→Gray conversion', C.gray],
    ['② CLAHE', 'Contrast enhancement\nclip=3.0, tile=8×8', C.accent],
    ['③ Median Filter', 'Noise removal\nksize=3', C.green],
    ['④ Otsu Threshold', 'Auto binarization\nLung segmentation', C.yellow],
    ['⑤ Morphology', 'Open(3×3)+Close(7×7)\nMask cleaning', C.red],
    ['⑥ Sobel Edge', 'Gradient magnitude\nStructural edges', 'A855F7'],
  ];
  stages.forEach((s, i) => {
    const x = 0.2 + i*2.0;
    sl.addShape(prs.ShapeType.rect, { x, y:4.35, w:1.85, h:0.6, fill:{ color:C.panel }, line:{ color:s[2], pt:1 } });
    sl.addText(s[0]+'\n'+s[1], { x: x+0.05, y:4.38, w:1.75, h:0.55, fontSize:7.5, color:C.white, fontFace:FONT, align:'center' });
  });
}

// ═══════════════════════════════════════════════════════════════════
//  SLIDE 7 – BEFORE vs AFTER DETAILS
// ═══════════════════════════════════════════════════════════════════
{
  const sl = prs.addSlide();
  addBg(sl);
  hdr(sl, 'Preprocessing: Before vs After Analysis', 'Key IP operations with visual comparison');

  const claheImg = imgExists('clahe_comparison.png');
  const edgeImg  = imgExists('edge_detection.png');
  const noiseImg = imgExists('noise_reduction.png');
  const segImg   = imgExists('segmentation.png');

  if (claheImg) {
    sl.addImage({ path: claheImg, x:0.2, y:1.15, w:5.8, h:1.55 });
    sl.addText('CLAHE Enhancement — Local Contrast Boost', { x:0.2, y:2.7, w:5.8, h:0.25, fontSize:8, color:C.accent, fontFace:FONT, align:'center' });
  }
  if (noiseImg) {
    sl.addImage({ path: noiseImg, x:6.2, y:1.15, w:5.7, h:1.55 });
    sl.addText('Median Filter — Noise Reduction (k=3)', { x:6.2, y:2.7, w:5.7, h:0.25, fontSize:8, color:C.green, fontFace:FONT, align:'center' });
  }
  if (segImg) {
    sl.addImage({ path: segImg, x:0.2, y:3.0, w:5.8, h:1.55 });
    sl.addText('Otsu Thresholding + Morphology — ROI Segmentation', { x:0.2, y:4.55, w:5.8, h:0.25, fontSize:8, color:C.yellow, fontFace:FONT, align:'center' });
  }
  if (edgeImg) {
    sl.addImage({ path: edgeImg, x:6.2, y:3.0, w:5.7, h:1.55 });
    sl.addText('Sobel Edge Detection — Structural Feature Map', { x:6.2, y:4.55, w:5.7, h:0.25, fontSize:8, color:C.red, fontFace:FONT, align:'center' });
  }
}

// ═══════════════════════════════════════════════════════════════════
//  SLIDE 8 – THREE-CHANNEL CNN INPUT
// ═══════════════════════════════════════════════════════════════════
{
  const sl = prs.addSlide();
  addBg(sl);
  hdr(sl, 'Three-Channel CNN Input Tensor', 'Custom 3-channel image designed for medical feature extraction');

  const chImg = imgExists('final_channels.png');
  if (chImg) {
    sl.addImage({ path: chImg, x:0.3, y:1.15, w:11.5, h:3.0 });
    sl.addText('3-Channel Stack: [CH0=CLAHE | CH1=Masked ROI | CH2=Sobel Edges]', { x:0.3, y:4.15, w:11.5, h:0.3, fontSize:9.5, color:C.accent, fontFace:FONT, align:'center' });
  }

  const channels = [
    ['Channel 0 — R', 'CLAHE Enhanced\nGrayscale', 'Global contrast-enhanced\nlung tissue visibility', C.accent],
    ['Channel 1 — G', 'Masked ROI\n(CLAHE × Morph mask)', 'Isolated lung parenchyma\nnoise-free region', C.green],
    ['Channel 2 — B', 'Sobel Magnitude\nEdge Map', 'Structural boundaries\ninfiltrate outlines', C.red],
  ];
  channels.forEach((c, i) => {
    const x = 0.3 + i*3.9;
    sl.addShape(prs.ShapeType.rect, { x, y:4.5, w:3.6, h:0.58, fill:{ color:C.panel }, line:{ color:c[3], pt:1 } });
    sl.addText([
      { text: c[0]+'\n', options:{ bold:true, color:c[3] } },
      { text: c[2], options:{ color:C.gray } }
    ], { x: x+0.1, y:4.53, w:3.4, h:0.52, fontSize:8.5, fontFace:FONT });
  });
}

module.exports = { prs, RES, C, FONT, hdr, box, bullet, imgExists };
