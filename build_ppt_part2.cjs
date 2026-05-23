
'use strict';
const { prs, RES, C, FONT, hdr, box, bullet, imgExists } = require('./build_ppt_part1.cjs');
const path = require('path');

// ═══════════════════════════════════════════════════════════════════
//  SLIDE 9 – DEEP LEARNING ARCHITECTURE
// ═══════════════════════════════════════════════════════════════════
{
  const sl = prs.addSlide();
  sl.background = { color: C.bg };
  hdr(sl, 'Deep Learning Architecture', 'ResNet50V2 with 2-Phase Transfer Learning Strategy');

  // Architecture flow boxes
  const arch = [
    { lbl:'Input\n224×224×3', col:C.gray, w:1.4 },
    { lbl:'ResNet50V2\nBackbone\n(pretrained ImageNet)', col:C.accent, w:2.2 },
    { lbl:'Global Average\nPooling 2D', col:C.yellow, w:1.8 },
    { lbl:'Dense 256\nReLU + BN\nDropout 0.4', col:'A855F7', w:1.8 },
    { lbl:'Dense 64\nReLU + BN\nDropout 0.3', col:'A855F7', w:1.6 },
    { lbl:'Dense 1\nSigmoid\nOutput', col:C.green, w:1.4 },
  ];
  let cx = 0.2;
  arch.forEach((a, i) => {
    sl.addShape(prs.ShapeType.rect, { x:cx, y:1.25, w:a.w, h:1.2, fill:{ color:C.panel }, line:{ color:a.col, pt:2 } });
    sl.addText(a.lbl, { x:cx, y:1.3, w:a.w, h:1.1, fontSize:9, bold:true, color:a.col, fontFace:FONT, align:'center', valign:'middle' });
    if (i < arch.length-1) {
      sl.addShape(prs.ShapeType.rect, { x:cx+a.w, y:1.82, w:0.2, h:0.12, fill:{ color:C.accent } });
    }
    cx += a.w + 0.22;
  });

  // Phase descriptions
  sl.addShape(prs.ShapeType.rect, { x:0.2, y:2.6, w:5.6, h:1.6, fill:{ color:'0F1B2D' }, line:{ color:C.accent, pt:2 } });
  sl.addText('Phase 1 — Feature Extraction (Frozen Backbone)', { x:0.3, y:2.65, w:5.4, h:0.35, fontSize:11, bold:true, color:C.accent, fontFace:FONT });
  bullet(sl, [
    'ResNet50V2 weights frozen (not trainable)',
    'Only top classifier layers trained',
    'LR = 1e-3  ·  Epochs: 12  ·  Batch: 32',
    'Final val accuracy: ~94.7%',
  ], 0.3, 3.0, 5.4, 9.5);

  sl.addShape(prs.ShapeType.rect, { x:6.1, y:2.6, w:5.6, h:1.6, fill:{ color:'0F1B2D' }, line:{ color:C.green, pt:2 } });
  sl.addText('Phase 2 — Fine-Tuning (Unfrozen Top 30 Layers)', { x:6.2, y:2.65, w:5.4, h:0.35, fontSize:11, bold:true, color:C.green, fontFace:FONT });
  bullet(sl, [
    'Top 30 ResNet50V2 layers unfrozen',
    'LR = 1e-4 with cosine decay schedule',
    'Epochs: 12-29  ·  EarlyStopping applied',
    'Final val accuracy: ~96.3%',
  ], 6.2, 3.0, 5.4, 9.5);

  // Model size
  sl.addShape(prs.ShapeType.rect, { x:0.2, y:4.3, w:11.5, h:0.5, fill:{ color:C.panel }, line:{ color:C.border, pt:1 } });
  sl.addText('ResNet50V2 Parameters: ~25.6M total  ·  Trainable (Phase 1): ~2.1M  ·  Trainable (Phase 2): ~8.9M  ·  Optimizer: Adam  ·  Loss: Binary Cross-Entropy', 
    { x:0.3, y:4.35, w:11.3, h:0.4, fontSize:9, color:C.gray, fontFace:FONT, align:'center' });
}

// ═══════════════════════════════════════════════════════════════════
//  SLIDE 10 – TRAINING CURVES
// ═══════════════════════════════════════════════════════════════════
{
  const sl = prs.addSlide();
  sl.background = { color: C.bg };
  hdr(sl, 'Training Strategy & Learning Curves', 'Two-phase training history — Accuracy · Loss · AUC · Recall');

  const tcImg = imgExists('training_curves.png');
  if (tcImg) {
    sl.addImage({ path: tcImg, x:0.2, y:1.15, w:7.8, h:3.55 });
    sl.addText('Training & Validation Curves (Phase 1 + Phase 2)', { x:0.2, y:4.7, w:7.8, h:0.25, fontSize:8.5, color:C.gray, fontFace:FONT, align:'center' });
  }

  // Key observations
  sl.addShape(prs.ShapeType.rect, { x:8.2, y:1.15, w:3.6, h:3.55, fill:{ color:C.panel }, line:{ color:C.border, pt:1 } });
  sl.addText('Key Observations', { x:8.3, y:1.2, w:3.4, h:0.35, fontSize:12, bold:true, color:C.accent, fontFace:FONT });
  bullet(sl, [
    'Phase 1 converges quickly in 12 epochs',
    'Phase 2 fine-tuning boosts accuracy from 94→96%',
    'Validation AUC reaches 0.994',
    'No significant overfitting observed',
    'LR decay prevents training instability',
    'Recall stays >90% throughout',
  ], 8.3, 1.55, 3.4, 9.5);

  sl.addShape(prs.ShapeType.rect, { x:8.2, y:3.55, w:3.6, h:1.15, fill:{ color:'0F1B2D' }, line:{ color:C.green, pt:1 } });
  sl.addText('Best Checkpoint', { x:8.3, y:3.6, w:3.4, h:0.3, fontSize:10, bold:true, color:C.green, fontFace:FONT });
  bullet(sl, ['Epoch 29', 'Val Loss: 0.106', 'Val AUC: 0.994'], 8.3, 3.9, 3.4, 9.5);
}

// ═══════════════════════════════════════════════════════════════════
//  SLIDE 11 – PERFORMANCE METRICS
// ═══════════════════════════════════════════════════════════════════
{
  const sl = prs.addSlide();
  sl.background = { color: C.bg };
  hdr(sl, 'Performance Metrics', 'Test Set Evaluation — Threshold Optimized at 0.94');

  // Big metric cards
  const metrics = [
    ['91.0%', 'Accuracy', C.accent],
    ['95.9%', 'Recall', C.green],
    ['90.3%', 'Precision', C.yellow],
    ['93.0%', 'F1-Score', 'A855F7'],
    ['94.5%', 'AUC-ROC', C.red],
    ['82.9%', 'Specificity', C.gray],
  ];
  metrics.forEach(([val, lbl, col], i) => {
    const col2 = i % 3;
    const row  = Math.floor(i/3);
    const x = 0.2 + col2*4.0;
    const y = 1.2 + row*1.3;
    sl.addShape(prs.ShapeType.rect, { x, y, w:3.7, h:1.2, fill:{ color:'0F1B2D' }, line:{ color:col, pt:2 } });
    sl.addText(val,  { x, y: y+0.1, w:3.7, h:0.65, fontSize:28, bold:true, color:col, fontFace:FONT, align:'center' });
    sl.addText(lbl,  { x, y: y+0.75, w:3.7, h:0.35, fontSize:11, color:C.white, fontFace:FONT, align:'center' });
  });

  // Confusion matrix numbers
  sl.addShape(prs.ShapeType.rect, { x:0.2, y:3.8, w:7.8, h:1.1, fill:{ color:C.panel }, line:{ color:C.border, pt:1 } });
  sl.addText('Confusion Matrix (Test Set: 624 images)', { x:0.3, y:3.85, w:7.6, h:0.3, fontSize:11, bold:true, color:C.accent, fontFace:FONT });
  const cm = [['','Predicted NORMAL','Predicted PNEUMONIA'],['Actual NORMAL','TN = 194 ✅','FP = 40 ❌'],['Actual PNEUMONIA','FN = 16 ❌','TP = 374 ✅']];
  cm.forEach((row, ri) => {
    row.forEach((cell, ci) => {
      const x = 0.3 + ci*2.55;
      const y = 4.15 + ri*0.24;
      const isHdr = ri===0||ci===0;
      sl.addText(cell, { x, y, w:2.5, h:0.22, fontSize:9, color: isHdr?C.accent:C.white, fontFace:FONT, bold:isHdr });
    });
  });

  const mImg = imgExists('metrics_summary.png');
  if (mImg) {
    sl.addImage({ path: mImg, x:8.2, y:3.8, w:3.6, h:1.1 });
  }
}

// ═══════════════════════════════════════════════════════════════════
//  SLIDE 12 – CONFUSION MATRIX & ROC CURVE
// ═══════════════════════════════════════════════════════════════════
{
  const sl = prs.addSlide();
  sl.background = { color: C.bg };
  hdr(sl, 'Confusion Matrix & ROC Curve', 'Visual performance analysis — TP/TN/FP/FN breakdown');

  const crImg = imgExists('confusion_roc.png');
  if (crImg) {
    sl.addImage({ path: crImg, x:0.2, y:1.15, w:7.8, h:3.6 });
    sl.addText('Confusion Matrix (left) · ROC Curve AUC=0.945 (right)', { x:0.2, y:4.75, w:7.8, h:0.25, fontSize:8.5, color:C.gray, fontFace:FONT, align:'center' });
  }

  // Explanation panel
  sl.addShape(prs.ShapeType.rect, { x:8.2, y:1.15, w:3.6, h:3.6, fill:{ color:C.panel }, line:{ color:C.border, pt:1 } });
  sl.addText('Clinical Interpretation', { x:8.3, y:1.2, w:3.4, h:0.35, fontSize:11, bold:true, color:C.accent, fontFace:FONT });

  const clinItems = [
    ['TP = 374', 'Pneumonia correctly\ndetected', C.green],
    ['TN = 194', 'Normal correctly\nidentified', C.accent],
    ['FP = 40', 'Normal misclassified\nas Pneumonia', C.yellow],
    ['FN = 16', 'Missed Pneumonia\ncases (critical)', C.red],
  ];
  clinItems.forEach(([lbl, desc, col], i) => {
    const y = 1.6 + i*0.72;
    sl.addShape(prs.ShapeType.rect, { x:8.25, y, w:3.45, h:0.66, fill:{ color:'0F1B2D' }, line:{ color:col, pt:1 } });
    sl.addText([
      { text: lbl+'\n', options:{ bold:true, color:col } },
      { text: desc, options:{ color:C.gray } },
    ], { x:8.35, y: y+0.05, w:3.25, h:0.58, fontSize:9, fontFace:FONT });
  });

  sl.addText('AUC=0.945 indicates excellent\ndiscrimination between classes', { x:8.25, y:4.53, w:3.45, h:0.45, fontSize:9, color:C.yellow, fontFace:FONT, italic:true });

  const thrImg = imgExists('threshold_optimisation.png');
  if (thrImg) {
    sl.addImage({ path: thrImg, x:0.2, y:4.9, w:11.7, h:0.0 });
  }
}

// ═══════════════════════════════════════════════════════════════════
//  SLIDE 13 – GRAD-CAM EXPLAINABILITY
// ═══════════════════════════════════════════════════════════════════
{
  const sl = prs.addSlide();
  sl.background = { color: C.bg };
  hdr(sl, 'Grad-CAM Explainability (XAI)', 'Gradient-weighted Class Activation Mapping — where the model looks');

  const gcImg = imgExists('gradcam_heatmaps.png');
  if (gcImg) {
    sl.addImage({ path: gcImg, x:0.2, y:1.15, w:8.2, h:3.55 });
    sl.addText('Grad-CAM overlays — NORMAL (cool colors) vs PNEUMONIA (warm/red regions)', { x:0.2, y:4.7, w:8.2, h:0.25, fontSize:8.5, color:C.gray, fontFace:FONT, align:'center' });
  }

  // Legend & explanation panel
  sl.addShape(prs.ShapeType.rect, { x:8.6, y:1.15, w:3.2, h:3.55, fill:{ color:C.panel }, line:{ color:C.border, pt:1 } });
  sl.addText('How Grad-CAM Works', { x:8.7, y:1.2, w:3.0, h:0.35, fontSize:11, bold:true, color:C.accent, fontFace:FONT });

  const gcSteps = [
    'Extract feature maps from last conv layer',
    'Compute gradient of output w.r.t. feature maps',
    'Weight maps by global average pooled gradients',
    'Apply ReLU → normalize → resize to 224×224',
    'Overlay as heatmap on original image',
  ];
  gcSteps.forEach((s, i) => {
    sl.addShape(prs.ShapeType.rect, { x:8.65, y: 1.6+i*0.42, w:3.1, h:0.38, fill:{ color:'0F1B2D' }, line:{ color:C.border, pt:1 } });
    sl.addText(`${i+1}. ${s}`, { x:8.72, y:1.63+i*0.42, w:2.96, h:0.32, fontSize:8.5, color:C.white, fontFace:FONT });
  });

  // Color legend
  const colors = [['🔴 Red/Warm','High model attention'],['🔵 Blue/Cool','Low model attention'],['⚠️ Pneumonia','Lung parenchyma focus'],['✅ Normal','Diffuse/peripheral']];
  colors.forEach(([lbl, desc], i) => {
    sl.addText(lbl, { x:8.65, y:3.75+i*0.22, w:1.5, h:0.2, fontSize:8, color:C.accent, fontFace:FONT, bold:true });
    sl.addText(desc, { x:10.1, y:3.75+i*0.22, w:1.65, h:0.2, fontSize:8, color:C.gray, fontFace:FONT });
  });
}

// ═══════════════════════════════════════════════════════════════════
//  SLIDE 14 – INFERENCE PIPELINE
// ═══════════════════════════════════════════════════════════════════
{
  const sl = prs.addSlide();
  sl.background = { color: C.bg };
  hdr(sl, 'Inference Pipeline Demonstration', 'End-to-end prediction on unseen chest X-ray images');

  const infImg = imgExists('inference_demo.png');
  if (infImg) {
    sl.addImage({ path: infImg, x:0.2, y:1.15, w:11.7, h:3.0 });
    sl.addText('Real inference output — Original · CNN Input · Grad-CAM · Prediction', { x:0.2, y:4.15, w:11.7, h:0.25, fontSize:8.5, color:C.gray, fontFace:FONT, align:'center' });
  }

  const pred1 = imgExists('prediction_output_1.png');
  const pred2 = imgExists('prediction_output_2.png');
  if (pred1) sl.addImage({ path: pred1, x:0.2, y:4.45, w:5.8, h:0.5 });
  if (pred2) sl.addImage({ path: pred2, x:6.2, y:4.45, w:5.7, h:0.5 });

  // Steps
  const steps = ['Upload X-ray', 'Apply 8-stage\nIP Pipeline', 'Forward Pass\nResNet50V2', 'Sigmoid → Threshold\n@ 0.94', 'Grad-CAM\nOverlay'];
  steps.forEach((s, i) => {
    sl.addShape(prs.ShapeType.rect, { x:0.2+i*2.36, y:4.45, w:2.2, h:0.52, fill:{ color:C.panel }, line:{ color:C.accent, pt:1 } });
    sl.addText(`${i+1}. ${s}`, { x:0.22+i*2.36, y:4.47, w:2.16, h:0.48, fontSize:8.5, color:C.white, fontFace:FONT, align:'center' });
  });
}

// ═══════════════════════════════════════════════════════════════════
//  SLIDE 15 – STREAMLIT WEB APPLICATION
// ═══════════════════════════════════════════════════════════════════
{
  const sl = prs.addSlide();
  sl.background = { color: C.bg };
  hdr(sl, 'Streamlit Web Application', 'Real-time pneumonia detection UI with full preprocessing viewer');

  // Feature boxes
  const features = [
    ['📤 Upload Panel', 'Drag-and-drop or browse\nMultiple file support', C.accent],
    ['🔬 IP Viewer', '8-stage preprocessing\nvisualizer grid', C.green],
    ['📊 Prediction', 'Confidence score, risk level\nThreshold slider', C.yellow],
    ['🔥 Grad-CAM', 'Real-time heatmap\noverlay generation', C.red],
  ];
  features.forEach((f, i) => {
    const x = 0.2 + i*2.96;
    sl.addShape(prs.ShapeType.rect, { x, y:1.15, w:2.75, h:1.05, fill:{ color:'0F1B2D' }, line:{ color:f[2], pt:2 } });
    sl.addText(f[0], { x, y:1.2, w:2.75, h:0.35, fontSize:11, bold:true, color:f[2], fontFace:FONT, align:'center' });
    sl.addText(f[1], { x, y:1.52, w:2.75, h:0.62, fontSize:9, color:C.white, fontFace:FONT, align:'center' });
  });

  // Screenshot placeholder / image
  const p1 = imgExists('prediction_output_1.png');
  const p100 = imgExists('prediction_output_100.png');
  if (p1) {
    sl.addImage({ path: p1, x:0.2, y:2.3, w:5.8, h:2.45 });
    sl.addText('Prediction Output Screen', { x:0.2, y:4.75, w:5.8, h:0.22, fontSize:8, color:C.gray, fontFace:FONT, align:'center' });
  }
  if (p100) {
    sl.addImage({ path: p100, x:6.2, y:2.3, w:5.6, h:2.45 });
    sl.addText('Grad-CAM & Preprocessing Viewer', { x:6.2, y:4.75, w:5.6, h:0.22, fontSize:8, color:C.gray, fontFace:FONT, align:'center' });
  }
}

// ═══════════════════════════════════════════════════════════════════
//  SLIDE 16 – CONCLUSION & FUTURE SCOPE
// ═══════════════════════════════════════════════════════════════════
{
  const sl = prs.addSlide();
  sl.background = { color: C.bg };
  hdr(sl, 'Conclusion & Future Scope', 'Project achievements and roadmap for clinical deployment');

  // Achievements
  sl.addShape(prs.ShapeType.rect, { x:0.2, y:1.15, w:5.6, h:3.5, fill:{ color:C.panel }, line:{ color:C.green, pt:2 } });
  sl.addText('✅ Project Achievements', { x:0.3, y:1.2, w:5.4, h:0.38, fontSize:13, bold:true, color:C.green, fontFace:FONT });
  bullet(sl, [
    '91.0% test accuracy on 624-image test set',
    '95.9% recall — minimizing missed pneumonia cases',
    '94.5% AUC-ROC — excellent class discrimination',
    '8-stage custom IP pipeline (CLAHE→Sobel→3ch CNN input)',
    'Grad-CAM XAI provides clinical interpretability',
    'Full Streamlit web app deployed and functional',
    'Threshold-optimized @ 0.94 for clinical sensitivity',
  ], 0.3, 1.58, 5.4, 10.5);

  // Future scope
  sl.addShape(prs.ShapeType.rect, { x:6.1, y:1.15, w:5.6, h:3.5, fill:{ color:C.panel }, line:{ color:C.accent, pt:2 } });
  sl.addText('🚀 Future Scope', { x:6.2, y:1.2, w:5.4, h:0.38, fontSize:13, bold:true, color:C.accent, fontFace:FONT });
  bullet(sl, [
    'Extend to multi-class: bacterial vs viral pneumonia',
    'EfficientNetV2 / Vision Transformer comparison',
    'LIME + SHAP alongside Grad-CAM for richer XAI',
    'FDA-compliant clinical validation study',
    'Mobile app deployment (TensorFlow Lite)',
    'Federated learning for privacy-preserving training',
    'Integration with hospital PACS/DICOM systems',
  ], 6.2, 1.58, 5.4, 10.5);

  // Bottom bar
  sl.addShape(prs.ShapeType.rect, { x:0.2, y:4.75, w:11.5, h:0.22, fill:{ color:'0F1B2D' }, line:{ color:C.border, pt:1 } });
  sl.addText('Pneumonia Detection using Chest X-ray Images with Deep Learning and Explainable AI  ·  Final Year Image Processing Project',
    { x:0.2, y:4.77, w:11.5, h:0.18, fontSize:8, color:C.gray, fontFace:FONT, align:'center' });
}

// ═══════════════════════════════════════════════════════════════════
//  SAVE
// ═══════════════════════════════════════════════════════════════════
const outPath = path.join(__dirname, 'Pneumonia_Detection_Presentation.pptx');
prs.writeFile({ fileName: outPath })
  .then(() => console.log('✅ Saved: ' + outPath))
  .catch(e => { console.error('❌ Error:', e); process.exit(1); });
