document.addEventListener('DOMContentLoaded', () => {
  const $ = id => document.getElementById(id);

  const els = {
    totalReq:   $('stat-total-req'),
    draftPct:   $('stat-draft-pct'),
    draftCount: $('stat-draft-count'),
    ttft:       $('stat-ttft'),
    tps:        $('stat-tps'),
    cost:       $('stat-cost'),
    tbody:      $('logs-tbody'),
    input:      $('prompt-input'),
    analyzeBtn: $('analyze-btn'),
    sendBtn:    $('send-api-btn'),
    refreshBtn: $('refresh-btn'),
    result:     $('analysis-result'),
    score:      $('res-score'),
    badge:      $('res-route-badge'),
    meter:      $('score-progress'),
    intents:    $('res-intents'),
    previewBox: $('response-preview-box'),
    previewPre: $('response-content'),
    status:     $('server-status'),
  };

  let routingChart, latencyChart;
  initCharts();
  poll();
  setInterval(poll, 3000);

  els.refreshBtn.addEventListener('click', poll);

  // --- Analyze ---
  els.analyzeBtn.addEventListener('click', async () => {
    const text = els.input.value.trim();
    if (!text) return;
    els.analyzeBtn.textContent = '…';
    try {
      const r = await fetch('/api/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt: text }),
      });
      const d = await r.json();
      showAnalysis(d);
      els.previewBox.classList.add('hidden');
    } catch (e) {
      console.error(e);
    } finally {
      els.analyzeBtn.textContent = 'Analyze';
    }
  });

  // --- Send ---
  els.sendBtn.addEventListener('click', async () => {
    const text = els.input.value.trim();
    if (!text) return;
    els.sendBtn.disabled = true;
    els.sendBtn.textContent = 'Routing…';
    try {
      const r = await fetch('/v1/chat/completions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ messages: [{ role: 'user', content: text }], stream: false }),
      });
      const d = await r.json();
      const meta = d.speculative_router || {};
      showAnalysis({
        complexity_score: meta.complexity_score || 0,
        suggested_route: meta.route || 'draft',
        detected_intents: [],
      });
      els.previewBox.classList.remove('hidden');
      els.previewPre.textContent = d.choices?.[0]?.message?.content || JSON.stringify(d, null, 2);
      poll();
    } catch (e) {
      els.previewBox.classList.remove('hidden');
      els.previewPre.textContent = 'Error: ' + e.message;
    } finally {
      els.sendBtn.disabled = false;
      els.sendBtn.textContent = 'Send request';
    }
  });

  function showAnalysis(d) {
    els.result.classList.remove('hidden');
    const score = d.complexity_score;
    els.score.textContent = score.toFixed(2);

    const pct = Math.min(100, score * 100);
    els.meter.style.width = pct + '%';
    els.meter.classList.toggle('high', score >= 0.55);

    const isTarget = d.suggested_route === 'target' || score >= 0.55;
    els.badge.textContent = isTarget ? 'target' : 'draft';
    els.badge.className = 'route-tag ' + (isTarget ? 'target' : 'draft');

    const intents = d.detected_intents || [];
    els.intents.innerHTML = intents
      .map(i => `<span class="intent-chip">${i}</span>`)
      .join('');
  }

  async function poll() {
    try {
      const r = await fetch('/api/metrics');
      if (!r.ok) {
        els.status.querySelector('.dot').style.background = 'var(--red)';
        return;
      }
      const d = await r.json();
      els.status.querySelector('.dot').style.background = 'var(--green)';

      els.totalReq.textContent = d.total_requests.toLocaleString();
      els.draftPct.textContent = d.total_requests ? d.draft_percentage + '%' : '—';
      els.draftCount.textContent = d.draft_count + ' draft / ' + d.target_count + ' target';
      els.ttft.textContent = d.total_requests ? d.avg_ttft_ms.toFixed(0) + ' ms' : '—';
      els.tps.textContent = d.total_requests ? d.avg_tps.toFixed(1) : '—';
      els.cost.textContent = '$' + d.estimated_cost_saved_usd.toFixed(4);

      updateCharts(d);
      updateTable(d.recent_requests || []);
    } catch (e) {
      els.status.querySelector('.dot').style.background = 'var(--red)';
    }
  }

  function updateCharts(d) {
    routingChart.data.datasets[0].data = [d.draft_count, d.target_count];
    routingChart.update('none');

    const reqs = (d.recent_requests || []).slice(0, 8).reverse();
    latencyChart.data.labels = reqs.map((_, i) => i + 1);
    latencyChart.data.datasets[0].data = reqs.map(r => r.ttft_ms);
    latencyChart.update('none');
  }

  function updateTable(logs) {
    if (!logs.length) {
      els.tbody.innerHTML = '<tr><td colspan="6" class="empty-state">No requests yet</td></tr>';
      return;
    }
    els.tbody.innerHTML = logs.map(r => {
      const isDraft = r.model_routed === 'draft';
      const cls = isDraft ? 'tag-draft' : 'tag-target';
      return `<tr>
        <td><code>${r.id.slice(-8)}</code></td>
        <td><span class="${cls}">${r.model_routed}</span></td>
        <td><code>${r.complexity_score.toFixed(2)}</code></td>
        <td>${(r.intents || []).join(', ') || '—'}</td>
        <td class="num"><code>${r.ttft_ms.toFixed(0)} ms</code></td>
        <td class="num"><code>${r.tps.toFixed(1)}</code></td>
      </tr>`;
    }).join('');
  }

  function initCharts() {
    Chart.defaults.color = '#63636e';
    Chart.defaults.font.family = 'Inter, system-ui, sans-serif';
    Chart.defaults.font.size = 11;

    routingChart = new Chart($('routingChart'), {
      type: 'doughnut',
      data: {
        labels: ['Draft', 'Target'],
        datasets: [{
          data: [0, 0],
          backgroundColor: ['#45a557', '#e5954a'],
          borderWidth: 0,
          spacing: 2,
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: '65%',
        plugins: {
          legend: {
            position: 'bottom',
            labels: { boxWidth: 8, padding: 12, usePointStyle: true, pointStyle: 'circle' }
          },
          title: { display: false },
        },
      },
    });

    latencyChart = new Chart($('latencyChart'), {
      type: 'bar',
      data: {
        labels: [],
        datasets: [{
          label: 'TTFT (ms)',
          data: [],
          backgroundColor: 'rgba(110, 86, 207, 0.5)',
          borderColor: '#6e56cf',
          borderWidth: 1,
          borderRadius: 3,
          barPercentage: 0.6,
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          title: {
            display: true,
            text: 'TTFT by request',
            align: 'start',
            font: { weight: 500, size: 11 },
            padding: { bottom: 12 },
          },
        },
        scales: {
          x: {
            grid: { display: false },
            border: { display: false },
            ticks: { display: false },
          },
          y: {
            grid: { color: '#2e2e32', lineWidth: 0.5 },
            border: { display: false },
            ticks: {
              callback: v => v + ' ms',
              maxTicksLimit: 4,
            },
          },
        },
      },
    });
  }
});
