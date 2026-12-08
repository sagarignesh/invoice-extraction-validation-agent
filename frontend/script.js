const state = {
  queuedFiles: [],
  results: [],
  selectedInvoiceId: null,
  currentPageIdx: 0,
  showOcrText: false,
};

const els = {
  systemStatusPill: document.getElementById('systemStatusPill'),
  settingsPanel: document.getElementById('settingsPanel'),
  toggleSettingsBtn: document.getElementById('toggleSettingsBtn'),
  closeSettingsBtn: document.getElementById('closeSettingsBtn'),
  saveSettingsBtn: document.getElementById('saveSettingsBtn'),
  clearSessionBtn: document.getElementById('clearSessionBtn'),
  ocrEngineSelect: document.getElementById('ocrEngineSelect'),
  ocrAvailabilityHint: document.getElementById('ocrAvailabilityHint'),
  llmProviderSelect: document.getElementById('llmProviderSelect'),
  llmAvailabilityHint: document.getElementById('llmAvailabilityHint'),
  llmModelInput: document.getElementById('llmModelInput'),
  toleranceInput: document.getElementById('toleranceInput'),
  requireTaxIdCheckbox: document.getElementById('requireTaxIdCheckbox'),

  kpiTotal: document.getElementById('kpiTotal'),
  kpiValid: document.getElementById('kpiValid'),
  kpiReview: document.getElementById('kpiReview'),
  kpiInvalid: document.getElementById('kpiInvalid'),

  dropZone: document.getElementById('dropZone'),
  fileInput: document.getElementById('fileInput'),
  browseBtn: document.getElementById('browseBtn'),
  runSamplesBtn: document.getElementById('runSamplesBtn'),
  queuedFilesContainer: document.getElementById('queuedFilesContainer'),
  queuedCountLabel: document.getElementById('queuedCountLabel'),
  queuedPreviewGrid: document.getElementById('queuedPreviewGrid'),
  clearQueueBtn: document.getElementById('clearQueueBtn'),
  processBtn: document.getElementById('processBtn'),

  processingBadge: document.getElementById('processingBadge'),
  stageStepper: document.getElementById('stageStepper'),
  stageLog: document.getElementById('stageLog'),

  resultsSection: document.getElementById('resultsSection'),
  batchTabs: document.getElementById('batchTabs'),
  invoiceBanner: document.getElementById('invoiceBanner'),
  invoicePreviewImg: document.getElementById('invoicePreviewImg'),
  imagePreviewWrap: document.getElementById('imagePreviewWrap'),
  ocrTextBox: document.getElementById('ocrTextBox'),
  prevPageBtn: document.getElementById('prevPageBtn'),
  nextPageBtn: document.getElementById('nextPageBtn'),
  pageIndicator: document.getElementById('pageIndicator'),
  toggleOcrTextBtn: document.getElementById('toggleOcrTextBtn'),

  extractedFieldsContainer: document.getElementById('extractedFieldsContainer'),
  validationSummaryContainer: document.getElementById('validationSummaryContainer'),
  jsonCodeBlock: document.getElementById('jsonCodeBlock'),
  copyJsonBtn: document.getElementById('copyJsonBtn'),

  downloadCsvBtn: document.getElementById('downloadCsvBtn'),
  downloadJsonBtn: document.getElementById('downloadJsonBtn'),
  downloadReportTxtBtn: document.getElementById('downloadReportTxtBtn'),
  downloadReportJsonBtn: document.getElementById('downloadReportJsonBtn'),
};

function escapeHtml(val) {
  return String(val ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function statusBadgeClass(status) {
  switch (status) {
    case 'PASS':
      return 'badge-pass';
    case 'WARNING':
      return 'badge-warning';
    case 'REVIEW REQUIRED':
      return 'badge-review';
    case 'ERROR':
      return 'badge-error';
    default:
      return 'badge-neutral';
  }
}

async function fetchConfigAndSession() {
  try {
    const [cfgRes, invRes] = await Promise.all([fetch('/api/config'), fetch('/api/invoices')]);
    if (cfgRes.ok) {
      const cfgData = await cfgRes.json();
      applyConfigToUI(cfgData);
    }
    if (invRes.ok) {
      const invData = await invRes.json();
      updateDashboard(invData.dashboard);
      if (invData.invoices && invData.invoices.length > 0) {
        state.results = invData.invoices;
        state.selectedInvoiceId = invData.invoices[0].invoice_id;
        renderResultsSection();
      }
    }
  } catch (err) {
    els.systemStatusPill.textContent = 'Backend offline';
  }
}

function applyConfigToUI(data) {
  const cfg = data.config || {};
  const ocrEngines = data.ocr_engines || {};
  const llm = data.llm_status || {};

  els.ocrEngineSelect.value = cfg.ocr_engine || 'auto';
  els.llmProviderSelect.value = cfg.llm_provider || 'ollama';
  els.llmModelInput.value = cfg.llm_model || '';
  els.toleranceInput.value = cfg.rounding_tolerance ?? 0.05;
  els.requireTaxIdCheckbox.checked = Boolean(cfg.require_tax_id);

  const availableList = Object.entries(ocrEngines)
    .filter(([, ok]) => ok)
    .map(([name]) => name);
  els.ocrAvailabilityHint.textContent = availableList.length
    ? `Available locally: ${availableList.join(', ')}`
    : 'No OCR engine detected';

  els.llmAvailabilityHint.textContent = llm.detail || '';

  const activeOcr = availableList[0] || 'none';
  const llmBadge = llm.available ? `${llm.provider}: ready` : `${llm.provider}: fallback mode`;
  els.systemStatusPill.textContent = `OCR: ${activeOcr} | ${llmBadge}`;
}

function updateDashboard(stats) {
  if (!stats) return;
  els.kpiTotal.textContent = stats.total_processed ?? 0;
  els.kpiValid.textContent = stats.valid_invoices ?? 0;
  els.kpiReview.textContent = stats.review_required ?? 0;
  els.kpiInvalid.textContent = stats.invalid_invoices ?? 0;
}

function resetStageStepper() {
  els.stageStepper.querySelectorAll('.stage-item').forEach((li) => {
    li.classList.remove('active', 'done');
  });
}

function setStageState(stageName, status) {
  const item = els.stageStepper.querySelector(`[data-stage="${stageName}"]`);
  if (!item) return;
  item.classList.remove('active', 'done');
  if (status === 'in_progress') item.classList.add('active');
  if (status === 'completed') item.classList.add('done');
}

function appendStageLog(message, isError = false) {
  const div = document.createElement('div');
  div.className = `stage-log-entry ${isError ? 'stage-log-error' : ''}`;
  div.textContent = `[${new Date().toLocaleTimeString()}] ${message}`;
  els.stageLog.appendChild(div);
  els.stageLog.scrollTop = els.stageLog.scrollHeight;
}

function addFilesToQueue(fileList) {
  const allowed = ['.pdf', '.jpg', '.jpeg', '.png'];
  for (const file of fileList) {
    const ext = file.name.slice(file.name.lastIndexOf('.')).toLowerCase();
    if (!allowed.includes(ext)) {
      appendStageLog(`Skipped unsupported file: ${file.name}`, true);
      continue;
    }
    state.queuedFiles.push(file);
  }
  renderQueuedFiles();
}

function renderQueuedFiles() {
  if (state.queuedFiles.length === 0) {
    els.queuedFilesContainer.classList.add('hidden');
    els.queuedPreviewGrid.innerHTML = '';
    return;
  }

  els.queuedFilesContainer.classList.remove('hidden');
  els.queuedCountLabel.textContent = `${state.queuedFiles.length} file(s) ready to process`;
  els.queuedPreviewGrid.innerHTML = '';

  state.queuedFiles.forEach((file) => {
    const card = document.createElement('div');
    card.className = 'queued-item';

    if (file.type.startsWith('image/')) {
      const img = document.createElement('img');
      img.className = 'queued-thumb';
      img.src = URL.createObjectURL(file);
      img.alt = file.name;
      card.appendChild(img);
    } else {
      const pdfBox = document.createElement('div');
      pdfBox.className = 'queued-thumb';
      pdfBox.textContent = 'PDF';
      card.appendChild(pdfBox);
    }

    const nameEl = document.createElement('div');
    nameEl.className = 'queued-name';
    nameEl.title = file.name;
    nameEl.textContent = file.name;
    card.appendChild(nameEl);

    const sizeEl = document.createElement('div');
    sizeEl.className = 'muted';
    sizeEl.textContent = `${(file.size / 1024).toFixed(1)} KB`;
    card.appendChild(sizeEl);

    els.queuedPreviewGrid.appendChild(card);
  });
}

async function processQueuedFiles() {
  if (state.queuedFiles.length === 0) return;

  const formData = new FormData();
  state.queuedFiles.forEach((f) => formData.append('files', f));
  formData.append('ocr_engine', els.ocrEngineSelect.value);
  formData.append('llm_provider', els.llmProviderSelect.value);
  if (els.llmModelInput.value.trim()) {
    formData.append('llm_model', els.llmModelInput.value.trim());
  }
  formData.append('rounding_tolerance', els.toleranceInput.value || '0.05');
  formData.append('require_tax_id', String(els.requireTaxIdCheckbox.checked));

  els.processBtn.disabled = true;
  els.runSamplesBtn.disabled = true;
  els.processingBadge.textContent = 'Processing...';
  els.processingBadge.className = 'badge badge-review';
  resetStageStepper();
  els.stageLog.innerHTML = '';
  appendStageLog(`Starting batch processing for ${state.queuedFiles.length} file(s)...`);

  try {
    const response = await fetch('/api/invoices/process-stream', {
      method: 'POST',
      body: formData,
    });

    if (!response.ok || !response.body) {
      const txt = await response.text();
      throw new Error(txt || `HTTP ${response.status}`);
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop() || '';

      for (const line of lines) {
        if (!line.trim()) continue;
        const evt = JSON.parse(line);
        if (evt.event === 'stage') {
          setStageState(evt.stage, evt.status);
          if (evt.status === 'completed') {
            appendStageLog(`${evt.file} -> ${evt.stage}: ${evt.message}`);
          }
        } else if (evt.event === 'file_error') {
          appendStageLog(`${evt.file} ERROR: ${evt.error}`, true);
        } else if (evt.event === 'complete') {
          updateDashboard(evt.dashboard);
          if (evt.results && evt.results.length > 0) {
            state.results = [...state.results, ...evt.results];
            state.selectedInvoiceId = evt.results[0].invoice_id;
            state.currentPageIdx = 0;
            renderResultsSection();
          }
          if (evt.errors && evt.errors.length > 0) {
            els.processingBadge.textContent = `Completed (${evt.errors.length} error)`;
            els.processingBadge.className = 'badge badge-warning';
          } else {
            els.processingBadge.textContent = 'Completed';
            els.processingBadge.className = 'badge badge-pass';
          }
          appendStageLog(`Batch finished: ${evt.processed_count} processed, ${evt.error_count} failed.`);
        }
      }
    }

    state.queuedFiles = [];
    renderQueuedFiles();
  } catch (err) {
    appendStageLog(`Pipeline error: ${err.message}`, true);
    els.processingBadge.textContent = 'Failed';
    els.processingBadge.className = 'badge badge-error';
  } finally {
    els.processBtn.disabled = false;
    els.runSamplesBtn.disabled = false;
  }
}

async function runSampleInvoices() {
  els.runSamplesBtn.disabled = true;
  els.processingBadge.textContent = 'Running Samples...';
  els.processingBadge.className = 'badge badge-review';
  resetStageStepper();
  els.stageLog.innerHTML = '';
  appendStageLog('Processing built-in sample invoices...');

  try {
    const res = await fetch('/api/samples/run', { method: 'POST' });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Failed to run sample invoices');

    ['Document uploaded', 'OCR processing', 'Text extraction', 'AI information extraction', 'Validation', 'Results generated'].forEach(
      (s) => setStageState(s, 'completed')
    );

    updateDashboard(data.dashboard);
    if (data.results && data.results.length > 0) {
      state.results = [...state.results, ...data.results];
      state.selectedInvoiceId = data.results[0].invoice_id;
      state.currentPageIdx = 0;
      renderResultsSection();
    }
    els.processingBadge.textContent = 'Completed';
    els.processingBadge.className = 'badge badge-pass';
    appendStageLog(`Processed ${data.processed_count} sample invoices.`);
  } catch (err) {
    appendStageLog(`Sample run failed: ${err.message}`, true);
    els.processingBadge.textContent = 'Error';
    els.processingBadge.className = 'badge badge-error';
  } finally {
    els.runSamplesBtn.disabled = false;
  }
}

function getSelectedResult() {
  return state.results.find((r) => r.invoice_id === state.selectedInvoiceId) || state.results[0] || null;
}

function renderResultsSection() {
  if (state.results.length === 0) {
    els.resultsSection.classList.add('hidden');
    return;
  }
  els.resultsSection.classList.remove('hidden');

  // Batch selector tabs
  els.batchTabs.innerHTML = '';
  state.results.forEach((res) => {
    const rep = res.validation_report;
    const invNum = res.standardized_invoice.invoice.invoice_number || 'No Inv #';
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `batch-tab ${res.invoice_id === state.selectedInvoiceId ? 'active' : ''}`;
    btn.innerHTML = `
      <span>${escapeHtml(res.standardized_invoice.extraction_metadata.source_file)}</span>
      <span class="muted">(${escapeHtml(invNum)})</span>
      <span class="badge ${statusBadgeClass(rep.overall_status)}">${escapeHtml(rep.overall_status)}</span>
    `;
    btn.addEventListener('click', () => {
      state.selectedInvoiceId = res.invoice_id;
      state.currentPageIdx = 0;
      renderResultsSection();
    });
    els.batchTabs.appendChild(btn);
  });

  const selected = getSelectedResult();
  if (!selected) return;

  renderSelectedInvoice(selected);
}

function getFieldStatusLookup(report) {
  const map = {};
  (report.field_results || []).forEach((item) => {
    map[item.field] = item;
  });
  return map;
}

function fieldStateClass(value, validationItem) {
  if (validationItem) {
    if (validationItem.status === 'ERROR') return 'state-error';
    if (validationItem.status === 'WARNING' || validationItem.status === 'REVIEW REQUIRED') return 'state-warning';
    if (validationItem.status === 'PASS') return 'state-pass';
  }
  if (value === null || value === undefined || value === '') return 'state-warning';
  return 'state-pass';
}

function renderFieldCard(label, value, validationItem, formatMoney = false) {
  const cls = fieldStateClass(value, validationItem);
  const displayVal =
    value === null || value === undefined || value === ''
      ? 'Missing (null)'
      : formatMoney && typeof value === 'number'
      ? value.toFixed(2)
      : String(value);

  const badgeHtml = validationItem
    ? `<span class="badge ${statusBadgeClass(validationItem.status)}">${escapeHtml(validationItem.status)}</span>`
    : '';
  const noteHtml =
    validationItem && validationItem.status !== 'PASS'
      ? `<div class="field-box-note">${escapeHtml(validationItem.issue)}</div>`
      : '';

  return `
    <div class="field-box ${cls}">
      <div class="field-box-label">
        <span>${escapeHtml(label)}</span>
        ${badgeHtml}
      </div>
      <div class="field-box-value">${escapeHtml(displayVal)}</div>
      ${noteHtml}
    </div>
  `;
}

function renderSelectedInvoice(res) {
  const std = res.standardized_invoice;
  const rep = res.validation_report;
  const meta = std.extraction_metadata;
  const lookup = getFieldStatusLookup(rep);

  // Banner
  els.invoiceBanner.innerHTML = `
    <div>
      <strong>${escapeHtml(meta.source_file)}</strong> &bull;
      Invoice #: <strong>${escapeHtml(std.invoice.invoice_number || 'Missing')}</strong> &bull;
      OCR: <span>${escapeHtml(meta.ocr_engine)} (${meta.ocr_confidence ?? 0}%)</span> &bull;
      Extractor: <span>${escapeHtml(meta.extraction_method)}</span>
    </div>
    <div>
      <span class="badge ${statusBadgeClass(rep.overall_status)}">${escapeHtml(rep.overall_status)}</span>
      <span class="muted" style="margin-left:8px;">${escapeHtml(rep.summary)}</span>
    </div>
  `;

  // Preview pane
  const pages = res.page_images || [];
  if (state.currentPageIdx >= pages.length) state.currentPageIdx = 0;
  els.pageIndicator.textContent = pages.length ? `Page ${state.currentPageIdx + 1} / ${pages.length}` : 'No preview';
  els.prevPageBtn.disabled = state.currentPageIdx <= 0;
  els.nextPageBtn.disabled = state.currentPageIdx >= pages.length - 1;
  els.invoicePreviewImg.src = pages[state.currentPageIdx] || '';
  els.ocrTextBox.textContent = res.ocr_text_preview || 'No OCR text available.';
  els.imagePreviewWrap.classList.toggle('hidden', state.showOcrText);
  els.ocrTextBox.classList.toggle('hidden', !state.showOcrText);
  els.toggleOcrTextBtn.textContent = state.showOcrText ? 'View Image Preview' : 'View OCR Text';

  // Extracted Fields Tab
  const inv = std.invoice;
  const ven = std.vendor;
  const cus = std.customer;
  const fin = std.financials;

  let fieldsHtml = `
    <h4 class="field-section-title">Invoice Details</h4>
    <div class="fields-grid">
      ${renderFieldCard('Invoice Number', inv.invoice_number, lookup['Invoice Number'])}
      ${renderFieldCard('Invoice Date', inv.invoice_date, lookup['Invoice Date'])}
      ${renderFieldCard('Due Date', inv.due_date, lookup['Due Date'])}
      ${renderFieldCard('PO Number', inv.purchase_order_number, null)}
      ${renderFieldCard('Currency', inv.currency, lookup['Currency'])}
    </div>

    <h4 class="field-section-title">Vendor &amp; Customer Information</h4>
    <div class="fields-grid">
      ${renderFieldCard('Vendor Name', ven.name, lookup['Vendor Name'])}
      ${renderFieldCard('Vendor Address', ven.address, lookup['Vendor Contact'])}
      ${renderFieldCard('Vendor Email', ven.email, lookup['Vendor Email'] || lookup['Vendor Contact'])}
      ${renderFieldCard('Vendor Phone', ven.phone, lookup['Vendor Contact'])}
      ${renderFieldCard('Vendor Tax ID', ven.tax_id, lookup['Vendor Tax ID'])}
      ${renderFieldCard('Customer Name', cus.name, lookup['Customer Name'])}
      ${renderFieldCard('Customer Address', cus.address, lookup['Customer Address'])}
      ${renderFieldCard('Customer Tax ID', cus.tax_id, null)}
    </div>

    <h4 class="field-section-title">Financial Summary</h4>
    <div class="fields-grid">
      ${renderFieldCard('Subtotal', fin.subtotal, lookup['Subtotal'], true)}
      ${renderFieldCard('Tax Rate (%)', fin.tax_rate, lookup['Tax Rate'])}
      ${renderFieldCard('Tax Amount', fin.tax_amount, lookup['Tax Amount'], true)}
      ${renderFieldCard('Discount', fin.discount, lookup['Discount Sign'], true)}
      ${renderFieldCard('Shipping', fin.shipping, lookup['Shipping Sign'], true)}
      ${renderFieldCard('Total Amount', fin.total_amount, lookup['Total Amount'], true)}
      ${renderFieldCard('Amount Due', fin.amount_due, lookup['Amount Due'], true)}
    </div>
  `;

  fieldsHtml += `<h4 class="field-section-title">Line Items (${std.line_items.length})</h4>`;
  if (std.line_items.length === 0) {
    fieldsHtml += `<div class="field-box state-warning">No line items extracted from document.</div>`;
  } else {
    fieldsHtml += `
      <table class="data-table">
        <thead>
          <tr>
            <th>#</th>
            <th>Description</th>
            <th>Qty</th>
            <th>Unit Price</th>
            <th>Tax %</th>
            <th>Line Total</th>
          </tr>
        </thead>
        <tbody>
          ${std.line_items
            .map(
              (item, idx) => `
              <tr>
                <td>${idx + 1}</td>
                <td class="${item.description ? '' : 'state-error'}">${escapeHtml(item.description ?? 'Missing')}</td>
                <td class="${item.quantity !== null ? '' : 'state-error'}">${escapeHtml(item.quantity ?? 'Missing')}</td>
                <td>${item.unit_price !== null ? Number(item.unit_price).toFixed(2) : 'null'}</td>
                <td>${item.tax_rate !== null ? item.tax_rate + '%' : '-'}</td>
                <td>${item.line_total !== null ? Number(item.line_total).toFixed(2) : 'null'}</td>
              </tr>`
            )
            .join('')}
        </tbody>
      </table>
    `;
  }
  els.extractedFieldsContainer.innerHTML = fieldsHtml;

  // Validation Report Tab
  let valHtml = `
    <div class="report-metrics">
      <div class="metric-chip">Checked: ${rep.fields_checked}</div>
      <div class="metric-chip" style="color:var(--pass-text);">Passed: ${rep.passed_count}</div>
      <div class="metric-chip" style="color:var(--warn-text);">Warnings: ${rep.warning_count}</div>
      <div class="metric-chip" style="color:var(--review-text);">Review: ${rep.review_required_count}</div>
      <div class="metric-chip" style="color:var(--err-text);">Errors: ${rep.error_count}</div>
    </div>
    <table class="data-table">
      <thead>
        <tr>
          <th>Field</th>
          <th>Extracted Value</th>
          <th>Status</th>
          <th>Issue</th>
          <th>Source</th>
        </tr>
      </thead>
      <tbody>
        ${rep.field_results
          .map(
            (r) => `
            <tr>
              <td><strong>${escapeHtml(r.field)}</strong></td>
              <td>${r.extracted_value === null || r.extracted_value === undefined ? '<em>Missing</em>' : escapeHtml(r.extracted_value)}</td>
              <td><span class="badge ${statusBadgeClass(r.status)}">${escapeHtml(r.status)}</span></td>
              <td>${escapeHtml(r.issue)}</td>
              <td class="muted">${escapeHtml(r.source_reference || '-')}</td>
            </tr>`
          )
          .join('')}
      </tbody>
    </table>
  `;

  if (rep.recommended_actions && rep.recommended_actions.length > 0) {
    valHtml += `
      <div class="actions-box">
        <h4>Recommended Corrections / Manual Review Actions</h4>
        <ul>
          ${rep.recommended_actions.map((a) => `<li>${escapeHtml(a)}</li>`).join('')}
        </ul>
      </div>
    `;
  }
  els.validationSummaryContainer.innerHTML = valHtml;

  // Structured JSON Tab
  els.jsonCodeBlock.textContent = JSON.stringify(std, null, 2);
}

// Event Listeners
els.toggleSettingsBtn.addEventListener('click', () => els.settingsPanel.classList.toggle('hidden'));
els.closeSettingsBtn.addEventListener('click', () => els.settingsPanel.classList.add('hidden'));

els.saveSettingsBtn.addEventListener('click', async () => {
  const payload = {
    ocr_engine: els.ocrEngineSelect.value,
    llm_provider: els.llmProviderSelect.value,
    llm_model: els.llmModelInput.value.trim(),
    rounding_tolerance: parseFloat(els.toleranceInput.value || '0.05'),
    require_tax_id: els.requireTaxIdCheckbox.checked,
  };
  const res = await fetch('/api/config', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (res.ok) {
    const cfgRes = await fetch('/api/config');
    if (cfgRes.ok) applyConfigToUI(await cfgRes.json());
    els.settingsPanel.classList.add('hidden');
  }
});

els.clearSessionBtn.addEventListener('click', async () => {
  await fetch('/api/invoices', { method: 'DELETE' });
  state.results = [];
  state.selectedInvoiceId = null;
  updateDashboard({ total_processed: 0, valid_invoices: 0, review_required: 0, invalid_invoices: 0 });
  renderResultsSection();
  resetStageStepper();
  els.stageLog.innerHTML = '<p class="muted">Session cleared.</p>';
  els.processingBadge.textContent = 'Idle';
  els.processingBadge.className = 'badge badge-neutral';
});

els.browseBtn.addEventListener('click', (e) => {
  e.stopPropagation();
  els.fileInput.click();
});
els.dropZone.addEventListener('click', () => els.fileInput.click());
els.fileInput.addEventListener('change', (e) => {
  addFilesToQueue(e.target.files);
  e.target.value = '';
});

els.dropZone.addEventListener('dragover', (e) => {
  e.preventDefault();
  els.dropZone.classList.add('drag-over');
});
els.dropZone.addEventListener('dragleave', () => els.dropZone.classList.remove('drag-over'));
els.dropZone.addEventListener('drop', (e) => {
  e.preventDefault();
  els.dropZone.classList.remove('drag-over');
  addFilesToQueue(e.dataTransfer.files);
});

els.clearQueueBtn.addEventListener('click', () => {
  state.queuedFiles = [];
  renderQueuedFiles();
});
els.processBtn.addEventListener('click', processQueuedFiles);
els.runSamplesBtn.addEventListener('click', runSampleInvoices);

els.prevPageBtn.addEventListener('click', () => {
  if (state.currentPageIdx > 0) {
    state.currentPageIdx -= 1;
    renderSelectedInvoice(getSelectedResult());
  }
});
els.nextPageBtn.addEventListener('click', () => {
  const sel = getSelectedResult();
  if (sel && state.currentPageIdx < sel.page_images.length - 1) {
    state.currentPageIdx += 1;
    renderSelectedInvoice(sel);
  }
});
els.toggleOcrTextBtn.addEventListener('click', () => {
  state.showOcrText = !state.showOcrText;
  const sel = getSelectedResult();
  if (sel) renderSelectedInvoice(sel);
});

document.querySelectorAll('.tab-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tab-btn').forEach((b) => b.classList.remove('active'));
    document.querySelectorAll('.tab-content').forEach((c) => c.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById(btn.dataset.tab).classList.add('active');
  });
});

els.copyJsonBtn.addEventListener('click', async () => {
  await navigator.clipboard.writeText(els.jsonCodeBlock.textContent);
  els.copyJsonBtn.textContent = 'Copied!';
  setTimeout(() => (els.copyJsonBtn.textContent = 'Copy JSON'), 1500);
});

els.downloadJsonBtn.addEventListener('click', () => {
  const sel = getSelectedResult();
  if (sel) window.location.href = sel.json_download_url;
});
els.downloadReportTxtBtn.addEventListener('click', () => {
  const sel = getSelectedResult();
  if (sel) window.location.href = `${sel.report_download_url}?format=txt`;
});
els.downloadReportJsonBtn.addEventListener('click', () => {
  const sel = getSelectedResult();
  if (sel) window.location.href = `${sel.report_download_url}?format=json`;
});
els.downloadCsvBtn.addEventListener('click', () => {
  window.location.href = '/api/invoices/export/csv';
});

fetchConfigAndSession();
