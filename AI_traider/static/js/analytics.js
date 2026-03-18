/**
 * analytics.js — Логика страницы аналитики
 *
 * Строит графики с помощью Chart.js:
 *  - Equity Curve (линейный)
 *  - Распределение P&L по сделкам (гистограмма)
 *  - Причины выхода (пончик / doughnut)
 *  - Средний P&L по типу выхода (bar)
 */

// Chart.js глобальные настройки для тёмной темы
Chart.defaults.color = '#7d8590';
Chart.defaults.borderColor = '#30363d';

let isBacktest   = true;
let equityChart  = null;
let pnlDistChart = null;
let exitChart    = null;
let avgPnlChart  = null;

document.addEventListener('DOMContentLoaded', () => {
  loadAll();
  setInterval(loadAll, 10000);
});

function setSource(backtest) {
  isBacktest = backtest;
  document.getElementById('src-backtest').classList.toggle('active', backtest);
  document.getElementById('src-live').classList.toggle('active', !backtest);
  loadAll();
}

async function loadAll() {
  await Promise.all([
    loadStatus(),
    loadMetrics(),
    loadEquity(),
    loadTrades(),
  ]);
}

async function loadStatus() {
  try {
    const res  = await fetch('/api/status');
    const data = await res.json();
    const badge = document.getElementById('model-badge');
    const text  = document.getElementById('model-text');
    badge.className = data.model_ready ? 'agent-badge running' : 'agent-badge stopped';
    text.textContent = data.model_ready ? 'Модель готова' : 'Модель не загружена';
  } catch {}
}

async function loadMetrics() {
  try {
    const res  = await fetch(`/api/metrics?is_backtest=${isBacktest}`);
    const data = await res.json();

    if (data.error) {
      ['m-total','m-pnl','m-pf','m-dd'].forEach(id => {
        document.getElementById(id).textContent = '—';
      });
      renderMetricsTable({});
      return;
    }

    // Карточки
    document.getElementById('m-total').textContent = data.total_trades || 0;
    document.getElementById('m-wl').textContent    =
      `${data.winning_trades || 0}W / ${data.losing_trades || 0}L · Win Rate: ${((data.win_rate || 0)*100).toFixed(1)}%`;

    const pnl = data.total_pnl || 0;
    const pnlEl = document.getElementById('m-pnl');
    pnlEl.textContent = (pnl >= 0 ? '+$' : '-$') + fmt(Math.abs(pnl));
    pnlEl.className   = 'metric-value ' + (pnl >= 0 ? 'positive' : 'negative');
    document.getElementById('m-pnl-sub').textContent =
      `Ср. выигрыш: +$${fmt(data.avg_win)} / Ср. убыток: -$${fmt(Math.abs(data.avg_loss))}`;

    const pf = data.profit_factor || 0;
    const pfEl = document.getElementById('m-pf');
    pfEl.textContent = pf >= 999 ? '∞' : pf.toFixed(3);
    pfEl.className   = 'metric-value ' + (pf > 1.5 ? 'positive' : pf < 1 ? 'negative' : 'neutral');
    document.getElementById('m-pf-sub').textContent =
      `Sharpe: ${(data.sharpe_ratio || 0).toFixed(3)}`;

    const dd = data.max_drawdown_pct || 0;
    const ddEl = document.getElementById('m-dd');
    ddEl.textContent = dd.toFixed(2) + '%';
    ddEl.className   = 'metric-value ' + (dd > -10 ? 'positive' : dd > -20 ? 'neutral' : 'negative');
    document.getElementById('m-dd-sub').textContent = 'Максимальная просадка';

    renderMetricsTable(data);

  } catch (e) {
    console.error('Ошибка метрик:', e);
  }
}

async function loadEquity() {
  try {
    const res    = await fetch(`/api/equity?is_backtest=${isBacktest}`);
    const points = await res.json();

    if (!points || points.length === 0) return;

    const labels = points.map(p => {
      const d = new Date(p.timestamp);
      return d.toLocaleDateString('ru-RU', { month: 'short', day: 'numeric' });
    });
    const values = points.map(p => p.equity);

    // Цвет линии зависит от итогового результата
    const finalColor = values[values.length - 1] >= values[0] ? '#3fb950' : '#f85149';

    if (equityChart) equityChart.destroy();
    equityChart = new Chart(document.getElementById('equity-chart'), {
      type: 'line',
      data: {
        labels,
        datasets: [{
          label:            'Equity ($)',
          data:             values,
          borderColor:      finalColor,
          backgroundColor:  finalColor + '20',
          fill:             true,
          tension:          0.3,
          pointRadius:      0,
          pointHitRadius:   8,
          borderWidth:      2,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { intersect: false, mode: 'index' },
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: ctx => ` $${ctx.parsed.y.toLocaleString('en-US', { minimumFractionDigits: 2 })}`,
            },
          },
        },
        scales: {
          x: {
            ticks: {
              maxTicksLimit: 10,
              maxRotation: 0,
            },
            grid: { display: false },
          },
          y: {
            ticks: {
              callback: v => '$' + (v / 1000).toFixed(1) + 'k',
            },
          },
        },
      },
    });
  } catch (e) {
    console.error('Ошибка equity:', e);
  }
}

async function loadTrades() {
  try {
    const res    = await fetch(`/api/trades?is_backtest=${isBacktest}&limit=500`);
    const trades = await res.json();

    const closed = trades.filter(t => t.exit_time && t.pnl !== null);
    if (closed.length === 0) return;

    renderPnlDistribution(closed);
    renderExitReasons(closed);
    renderAvgPnlByReason(closed);

  } catch (e) {
    console.error('Ошибка загрузки сделок:', e);
  }
}

function renderPnlDistribution(trades) {
  const pnls = trades.map(t => t.pnl_pct || 0);

  // Гистограмма: разбиваем на корзины
  const min    = Math.floor(Math.min(...pnls));
  const max    = Math.ceil(Math.max(...pnls));
  const bins   = 20;
  const step   = (max - min) / bins || 1;
  const counts = Array(bins).fill(0);
  const labels = [];
  const colors = [];

  for (let i = 0; i < bins; i++) {
    const lo = min + i * step;
    const hi = lo + step;
    labels.push(`${lo.toFixed(1)}%`);
    counts[i] = pnls.filter(p => p >= lo && p < hi).length;
    colors.push((lo + hi) / 2 >= 0 ? '#2ea04380' : '#da363380');
  }

  if (pnlDistChart) pnlDistChart.destroy();
  pnlDistChart = new Chart(document.getElementById('pnl-dist-chart'), {
    type: 'bar',
    data: {
      labels,
      datasets: [{
        label:           'Кол-во сделок',
        data:            counts,
        backgroundColor: colors,
        borderColor:     colors.map(c => c.replace('80', 'cc')),
        borderWidth:     1,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: {
          ticks: { maxTicksLimit: 8, maxRotation: 0 },
          grid:  { display: false },
        },
        y: { ticks: { stepSize: 1 } },
      },
    },
  });
}

function renderExitReasons(trades) {
  const counts = {};
  trades.forEach(t => {
    const r = t.exit_reason || 'unknown';
    counts[r] = (counts[r] || 0) + 1;
  });

  const labels = Object.keys(counts).map(r => ({
    'stop_loss':   'Стоп-лосс',
    'take_profit': 'Тейк-профит',
    'signal':      'Сигнал',
    'end_of_data': 'Конец данных',
  }[r] || r));

  const colors = Object.keys(counts).map(r => ({
    'stop_loss':   '#da3633',
    'take_profit': '#2ea043',
    'signal':      '#1f6feb',
    'end_of_data': '#7d8590',
  }[r] || '#e3b341'));

  if (exitChart) exitChart.destroy();
  exitChart = new Chart(document.getElementById('exit-reasons-chart'), {
    type: 'doughnut',
    data: {
      labels,
      datasets: [{
        data:             Object.values(counts),
        backgroundColor:  colors.map(c => c + '99'),
        borderColor:      colors,
        borderWidth:      2,
        hoverOffset:      8,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: true,
      plugins: {
        legend: {
          position: 'bottom',
          labels:   { padding: 12, font: { size: 12 } },
        },
      },
    },
  });
}

function renderAvgPnlByReason(trades) {
  const groups = {};
  trades.forEach(t => {
    const r = t.exit_reason || 'unknown';
    if (!groups[r]) groups[r] = [];
    groups[r].push(t.pnl || 0);
  });

  const labels = Object.keys(groups).map(r => ({
    'stop_loss':   'Стоп-лосс',
    'take_profit': 'Тейк-профит',
    'signal':      'Сигнал',
    'end_of_data': 'Конец',
  }[r] || r));

  const avgs = Object.values(groups).map(arr =>
    arr.reduce((a, b) => a + b, 0) / arr.length
  );

  const colors = avgs.map(v => (v >= 0 ? '#2ea04399' : '#da363399'));
  const borderColors = avgs.map(v => (v >= 0 ? '#3fb950' : '#f85149'));

  if (avgPnlChart) avgPnlChart.destroy();
  avgPnlChart = new Chart(document.getElementById('avg-pnl-chart'), {
    type: 'bar',
    data: {
      labels,
      datasets: [{
        label:           'Средний P&L ($)',
        data:            avgs.map(v => parseFloat(v.toFixed(2))),
        backgroundColor: colors,
        borderColor:     borderColors,
        borderWidth:     2,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        y: {
          ticks: {
            callback: v => (v >= 0 ? '+$' : '-$') + Math.abs(v).toFixed(0),
          },
        },
        x: { grid: { display: false } },
      },
    },
  });
}

function renderMetricsTable(data) {
  const metrics1 = [
    ['Всего сделок',   data.total_trades    ?? '—'],
    ['Прибыльных',     data.winning_trades  ?? '—'],
    ['Убыточных',      data.losing_trades   ?? '—'],
    ['Win Rate',       data.win_rate != null ? ((data.win_rate * 100).toFixed(1) + '%') : '—'],
  ];
  const metrics2 = [
    ['Общий P&L',      data.total_pnl != null ? `$${fmt(data.total_pnl)}` : '—'],
    ['Средний выигрыш', data.avg_win != null   ? `+$${fmt(data.avg_win)}`  : '—'],
    ['Средний убыток',  data.avg_loss != null  ? `-$${fmt(Math.abs(data.avg_loss))}` : '—'],
    ['Profit Factor',   data.profit_factor != null ? (data.profit_factor >= 999 ? '∞' : data.profit_factor.toFixed(3)) : '—'],
  ];
  const metrics3 = [
    ['Sharpe Ratio',   data.sharpe_ratio != null     ? data.sharpe_ratio.toFixed(3)     : '—'],
    ['Макс. просадка', data.max_drawdown_pct != null ? data.max_drawdown_pct.toFixed(2) + '%' : '—'],
    ['Sharpe > 1',     data.sharpe_ratio != null     ? (data.sharpe_ratio > 1 ? '✅' : '❌') : '—'],
    ['PF > 1.5',       data.profit_factor != null    ? (data.profit_factor > 1.5 ? '✅' : '❌') : '—'],
  ];

  [metrics1, metrics2, metrics3].forEach((metrics, i) => {
    document.getElementById(`metrics-table${i > 0 ? '-' + (i+1) : ''}`).innerHTML =
      metrics.map(([k, v]) => `
        <div class="position-row" style="padding: 10px 20px;">
          <span class="position-key">${k}</span>
          <span class="position-val">${v}</span>
        </div>
      `).join('');
  });
}

// ── Форматирование ───────────────────────────────────────────────────────────
function fmt(n) {
  if (n === null || n === undefined || isNaN(n)) return '—';
  return Number(n).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}
