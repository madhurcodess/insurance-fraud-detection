/* FraudShield - Main JavaScript */

document.addEventListener('DOMContentLoaded', () => {
  initSidebar();
  initClock();
  autoHideAlerts();
});

/* ── SIDEBAR TOGGLE ── */
function initSidebar() {
  const toggle  = document.getElementById('sidebarToggle');
  const sidebar = document.getElementById('sidebar');
  const wrapper = document.getElementById('mainWrapper');
  if (!toggle) return;

  toggle.addEventListener('click', () => {
    if (window.innerWidth <= 992) {
      sidebar.classList.toggle('mobile-open');
    } else {
      sidebar.classList.toggle('collapsed');
      wrapper.classList.toggle('collapsed');
    }
  });

  document.addEventListener('click', (e) => {
    if (window.innerWidth <= 992 &&
        !sidebar.contains(e.target) &&
        !toggle.contains(e.target)) {
      sidebar.classList.remove('mobile-open');
    }
  });
}

/* ── LIVE CLOCK ── */
function initClock() {
  const el = document.getElementById('headerTime');
  if (!el) return;
  const update = () => {
    el.textContent = new Date().toLocaleTimeString('en-US', {
      hour: '2-digit', minute: '2-digit', second: '2-digit'
    });
  };
  update();
  setInterval(update, 1000);
}

/* ── AUTO HIDE ALERTS ── */
function autoHideAlerts() {
  document.querySelectorAll('.animated-alert').forEach(alert => {
    setTimeout(() => {
      const bs = bootstrap.Alert.getOrCreateInstance(alert);
      bs.close();
    }, 6000);
  });
}

/* ── LIVE FRAUD PREDICT (Claim Form) ── */
let predictTimer = null;

function triggerLivePredict() {
  clearTimeout(predictTimer);
  predictTimer = setTimeout(livePredict, 800);
}

async function livePredict() {
  const getVal = id => {
    const el = document.getElementById(id);
    return el ? el.value : '';
  };

  const payload = {
    claim_amount:          parseFloat(getVal('claim_amount')) || 0,
    previous_claims:       parseInt(getVal('previous_claims')) || 0,
    age:                   parseInt(getVal('age')) || 35,
    vehicle_age:           parseInt(getVal('vehicle_age')) || 0,
    witnesses:             parseInt(getVal('witnesses')) || 0,
    incident_severity:     getVal('incident_severity') || 'Minor',
    authorities_contacted: document.getElementById('authorities_contacted')?.checked,
    months_as_customer:    parseInt(getVal('months_as_customer')) || 24,
    policy_annual_premium: parseFloat(getVal('policy_annual_premium')) || 900,
    umbrella_limit:        parseFloat(getVal('umbrella_limit')) || 0,
    capital_gains:         parseFloat(getVal('capital_gains')) || 0,
    capital_loss:          parseFloat(getVal('capital_loss')) || 0,
    policy_type:           getVal('policy_type') || 'Auto',
    gender:                getVal('gender') || 'Male',
    marital_status:        getVal('marital_status') || 'Single',
  };

  if (!payload.claim_amount) return;

  try {
    const res    = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    const result = await res.json();
    updatePredictionBox(result);
  } catch (e) {
    console.warn('Live predict error:', e);
  }
}

function updatePredictionBox(result) {
  const box = document.getElementById('predictionBox');
  if (!box) return;

  const isFraud   = result.prediction === 'Fraudulent';
  const prob      = (result.probability * 100).toFixed(1);
  const riskColor = { Low: '#00897b', Medium: '#f4511e', High: '#e53935', Critical: '#b71c1c' };
  const fillColor = isFraud ? '#e53935' : '#00897b';

  box.className    = `prediction-box ${isFraud ? 'fraud-result' : 'legit-result'}`;
  box.style.display = 'block';

  box.innerHTML = `
    <div class="d-flex align-items-center gap-3 flex-wrap">
      <div class="text-center" style="min-width:120px">
        <div style="font-size:32px; color:${fillColor}">
          <i class="fas ${isFraud ? 'fa-exclamation-triangle' : 'fa-check-circle'}"></i>
        </div>
        <div style="font-size:18px; font-weight:700; color:${fillColor}; font-family:'DM Serif Display',serif">
          ${result.prediction}
        </div>
      </div>
      <div class="flex-1" style="flex:1; min-width:200px">
        <div class="mb-2">
          <div class="d-flex justify-content-between mb-1">
            <span style="font-size:13px; font-weight:600; color:var(--text-muted)">Fraud Probability</span>
            <span style="font-size:13px; font-weight:700; color:${fillColor}">${prob}%</span>
          </div>
          <div class="prob-bar">
            <div class="prob-fill" style="width:${prob}%; background:${fillColor}"></div>
          </div>
        </div>
        <div class="d-flex align-items-center gap-2">
          <span style="font-size:12px; color:var(--text-muted); font-weight:600">RISK LEVEL:</span>
          <span class="badge-pill" style="background:${riskColor[result.risk_level]}20; 
                color:${riskColor[result.risk_level]}; 
                border:1px solid ${riskColor[result.risk_level]}40">
            ${result.risk_level}
          </span>
        </div>
      </div>
      <div style="font-size:11px; color:var(--text-muted); max-width:180px; line-height:1.5">
        ${isFraud 
          ? '⚠ This claim shows fraud indicators. Further investigation is recommended.'
          : '✓ This claim appears legitimate based on the provided information.'}
      </div>
    </div>
  `;
}

/* ── DASHBOARD CHARTS ── */
function initDashboardCharts(monthlyData, policyStats, riskStats) {
  const fontFamily = "'DM Sans', sans-serif";

  // 1. Monthly Trend Chart
  const mCtx = document.getElementById('monthlyChart');
  if (mCtx && monthlyData) {
    new Chart(mCtx, {
      type: 'bar',
      data: {
        labels:   monthlyData.map(d => d.month),
        datasets: [
          {
            label: 'Total Claims',
            data:  monthlyData.map(d => d.total),
            backgroundColor: 'rgba(57,73,171,0.15)',
            borderColor: 'rgba(57,73,171,0.8)',
            borderWidth: 2,
            borderRadius: 6,
            order: 2,
          },
          {
            label: 'Fraud Claims',
            data:  monthlyData.map(d => d.fraud),
            backgroundColor: 'rgba(229,57,53,0.75)',
            borderColor: '#e53935',
            borderWidth: 0,
            borderRadius: 6,
            order: 1,
          }
        ]
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        plugins: {
          legend: { labels: { font: { family: fontFamily, size: 12 } } }
        },
        scales: {
          y: {
            beginAtZero: true,
            grid: { color: 'rgba(0,0,0,0.05)' },
            ticks: { font: { family: fontFamily } }
          },
          x: {
            grid: { display: false },
            ticks: { font: { family: fontFamily } }
          }
        }
      }
    });
  }

  // 2. Policy Type Doughnut
  const pCtx = document.getElementById('policyChart');
  if (pCtx && policyStats) {
    const labels  = Object.keys(policyStats);
    const totals  = labels.map(k => policyStats[k].total);
    const frauds  = labels.map(k => policyStats[k].fraud);
    new Chart(pCtx, {
      type: 'doughnut',
      data: {
        labels,
        datasets: [{
          label: 'Total',
          data: totals,
          backgroundColor: ['#1a237e','#3949ab','#e53935','#00897b','#f4511e'],
          borderWidth: 0,
          hoverOffset: 8,
        }]
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        cutout: '65%',
        plugins: {
          legend: {
            position: 'right',
            labels: { font: { family: fontFamily, size: 12 }, padding: 16 }
          }
        }
      }
    });
  }

  // 3. Risk Level Bar
  const rCtx = document.getElementById('riskChart');
  if (rCtx && riskStats) {
    new Chart(rCtx, {
      type: 'bar',
      data: {
        labels: ['Low', 'Medium', 'High', 'Critical'],
        datasets: [{
          label: 'Claims',
          data: [riskStats.Low, riskStats.Medium, riskStats.High, riskStats.Critical],
          backgroundColor: ['#00897b','#f4511e','#e53935','#b71c1c'],
          borderRadius: 6,
          borderWidth: 0,
        }]
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        indexAxis: 'y',
        plugins: { legend: { display: false } },
        scales: {
          x: {
            beginAtZero: true,
            grid: { color: 'rgba(0,0,0,0.05)' },
            ticks: { font: { family: fontFamily } }
          },
          y: {
            grid: { display: false },
            ticks: { font: { family: fontFamily, weight: '600' } }
          }
        }
      }
    });
  }

  // 4. Fraud vs Legit Gauge (Pie)
  const gCtx = document.getElementById('gaugeChart');
  if (gCtx) {
    const total = parseInt(gCtx.dataset.total) || 0;
    const fraud = parseInt(gCtx.dataset.fraud) || 0;
    new Chart(gCtx, {
      type: 'doughnut',
      data: {
        labels: ['Fraudulent', 'Legitimate'],
        datasets: [{
          data: [fraud, total - fraud],
          backgroundColor: ['#e53935', '#00897b'],
          borderWidth: 0,
          hoverOffset: 6,
        }]
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        cutout: '70%',
        plugins: {
          legend: { labels: { font: { family: fontFamily, size: 12 } } }
        }
      }
    });
  }
}

/* ── REPORTS PAGE CHARTS ── */
function initReportCharts(data) {
  const fontFamily = "'DM Sans', sans-serif";

  const sCtx = document.getElementById('summaryPie');
  if (sCtx && data) {
    new Chart(sCtx, {
      type: 'pie',
      data: {
        labels: ['Fraudulent', 'Legitimate'],
        datasets: [{
          data: [data.fraud, data.legit],
          backgroundColor: ['#e53935', '#00897b'],
          borderWidth: 0,
        }]
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        plugins: { legend: { labels: { font: { family: fontFamily } } } }
      }
    });
  }

  const stCtx = document.getElementById('statusBar');
  if (stCtx && data) {
    new Chart(stCtx, {
      type: 'bar',
      data: {
        labels: ['Approved', 'Rejected', 'Under Investigation', 'Pending'],
        datasets: [{
          data: [data.approved, data.rejected, data.under_inv,
                 data.total - data.approved - data.rejected - data.under_inv],
          backgroundColor: ['#00897b','#e53935','#0288d1','#f4511e'],
          borderRadius: 6,
          borderWidth: 0,
        }]
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          y: { beginAtZero: true, grid: { color: 'rgba(0,0,0,0.05)' }, ticks: { font: { family: fontFamily } } },
          x: { grid: { display: false }, ticks: { font: { family: fontFamily } } }
        }
      }
    });
  }
}
