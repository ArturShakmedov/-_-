/**
 * dashboard.js — Логика главного дашборда
 *
 * Отвечает за:
 *  - Инициализацию Lightweight Charts (свечной график + маркеры сделок)
 *  - Опрос API каждые 5 секунд (баланс, статус, сделки)
 *  - Обработку нажатий кнопок (Train / Backtest / Start / Stop)
 *  - Отображение тостов
 */

// ── Состояние ───────────────────────────────────────────────────────────────
let chart         = null;
let candleSeries  = null;
let markers       = [];
let currentPeriod = '30d';
let currentTab    = 'backtest';  // 'backtest' | 'live'
let refreshTimer  = null;

// ── Инициализация ────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  initChart();
  loadAll();
  // Автообновление каждые 5 секунд
  refreshTimer = setInterval(loadAll, 5000);
});

// ── Lightweight Charts ───────────────────────────────────────────────────────
function initChart() {
  const container = document.getElementById('price-chart');

  chart = LightweightCharts.createChart(container, {
    layout: {
      background:  { color: '#1c2128' },
      textColor:   '#7d8590',
    },
    grid: {
      vertLines:   { color: '#21262d' },
      horzLines:   { color: '#21262d' },
    },
    crosshair: {
      mode: LightweightCharts.CrosshairMode.Normal,
    },
    rightPriceScale: {
      borderColor: '#30363d',
    },
    timeScale: {
      borderColor:         '#30363d',
      timeVisible:         true,
      secondsVisible:      false,
    },
    watermark: {
      text:    '',
      visible: false,
    },
    width:  container.offsetWidth,
    height: 380,
  });

  candleSeries = chart.addCandlestickSeries({
    upColor:          '#2ea043',
    downColor:        '#da3633',
    borderUpColor:    '#3fb950',
    borderDownColor:  '#f85149',
    wickUpColor:      '#3fb950',
    wickDownColor:    '#f85149',
  });

  // Ресайз при изменении окна
  window.addEventListener('resize', () => {
    chart.applyOptions({ width: container.offsetWidth });
  });

  loadPriceData();
}

async function loadPriceData() {
  try {
    const res = await fetch(`/api/price-data?period=${currentPeriod}`);
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();

    if (!Array.isArray(data) || data.length === 0) return;

    candleSeries.setData(data);
    chart.timeScale().fitContent();

    // Восстанавливаем маркеры после перезагрузки данных
    if (markers.length > 0) {
      candleSeries.setMarkers(markers);
    }
  } catch (e) {
    console.error('Ошибка загрузки ценовых данных:', e);
  }
}

// Устанавливает маркеры на графике (зелёные стрелки = вход, красные = выход)
function setTradeMarkers(trades) {
  markers = [];
  for (const t of trades) {
    if (t.entry_time) {
      const ts = Math.floor(new Date(t.entry_time).getTime() / 1000);
      markers.push({
        time:     ts,
        position: 'belowBar',
        color:    '#3fb950',
        shape:    'arrowUp',
        text:     'BUY',
        size:     1,
      });
    }
    if (t.exit_time) {
      const ts = Math.floor(new Date(t.exit_time).getTime() / 1000);
      const color = (t.pnl > 0) ? '#388bfd' : '#f85149';
      markers.push({
        time:     ts,
        position: 'aboveBar',
        color:    color,
        shape:    'arrowDown',
        text:     `${t.pnl > 0 ? '+' : ''}${(t.pnl_pct || 0).toFixed(1)}%`,
        size:     1,
      });
    }
  }
  // Lightweight Charts требует маркеры в хронологическом порядке
  markers.sort((a, b) => a.time - b.time);
  if (candleSeries) candleSeries.setMarkers(markers);
}

// ── Переключение периода ─────────────────────────────────────────────────────
function changePeriod(period) {
  currentPeriod = period;
  document.querySelectorAll('.period-btn').forEach(b => {
    b.classList.toggle('active', b.textContent.toLowerCase().includes(
      period.replace('d', '').replace('30', '1m').replace('90', '3m').replace('180', '6m')
    ) || b.onclick?.toString().includes(period));
  });
  // Обновляем активную кнопку по значению onclick
  document.querySelectorAll('.period-btn').forEach(b => {
    b.classList.remove('active');
    if (b.getAttribute('onclick')?.includes(period)) b.classList.add('active');
  });
  loadPriceData();
}

// ── Переключение таблицы ─────────────────────────────────────────────────────
function switchTab(tab) {
  currentTab = tab;
  document.getElementById('tab-backtest').style.background =
    tab === 'backtest' ? 'var(--bg-hover)' : '';
  document.getElementById('tab-live').style.background =
    tab === 'live' ? 'var(--bg-hover)' : '';
  loadTrades();
}

// ── Загрузка всех данных ─────────────────────────────────────────────────────
async function loadAll() {
  await Promise.all([
    loadStatus(),
    loadMetrics(),
    loadTrades(),
  ]);
}

async function loadStatus() {
  try {
    const res  = await fetch('/api/status');
    const data = await res.json();

    // Модель
    const modelBadge = document.getElementById('model-badge');
    const modelText  = document.getElementById('model-text');
    if (data.model_ready) {
      modelBadge.className = 'agent-badge running';
      modelText.textContent = 'Модель готова';
    } else {
      modelBadge.className = 'agent-badge stopped';
      modelText.textContent = data.training?.running ? 'Обучение...' : 'Модель не загружена';
    }

    // Симулятор
    const agentBadge = document.getElementById('agent-badge');
    const agentText  = document.getElementById('agent-text');
    const sim = data.simulator || {};
    if (sim.is_running) {
      agentBadge.className = 'agent-badge running';
      agentText.textContent = `Агент: ${sim.symbol}`;
      document.getElementById('btn-start').style.display = 'none';
      document.getElementById('btn-stop').style.display  = 'inline-flex';
    } else {
      agentBadge.className = 'agent-badge stopped';
      agentText.textContent = 'Агент остановлен';
      document.getElementById('btn-start').style.display = 'inline-flex';
      document.getElementById('btn-stop').style.display  = 'none';
    }

    // Конфигурация
    const cfg = data.config || {};
    // Watchlist — показываем первый актив в заголовке графика
    const firstSymbol = (cfg.watchlist || [])[0] || cfg.symbol || '—';
    document.getElementById('symbol-label').textContent    = `${(cfg.watchlist||[]).length} активов`;
    document.getElementById('timeframe-label').textContent = cfg.timeframe || '—';
    document.getElementById('chart-symbol').textContent    = firstSymbol;

    // Баланс
    document.getElementById('m-balance').textContent       = '$' + fmt(sim.balance ?? cfg.initial_balance ?? 10000);
    document.getElementById('m-balance-init').textContent  = 'Начальный: $' + fmt(cfg.initial_balance ?? 10000);

    // Портфель (мультиактивные позиции)
    updatePortfolioCard(sim);

    // Конфигурация
    document.getElementById('cfg-sl').textContent     = cfg.stop_loss_pct   ? (cfg.stop_loss_pct * 100).toFixed(1)   + '%' : '—';
    document.getElementById('cfg-tp').textContent     = cfg.take_profit_pct ? (cfg.take_profit_pct * 100).toFixed(1) + '%' : '—';
    document.getElementById('cfg-maxpos').textContent = cfg.max_positions   ? cfg.max_positions + ' позиций'          : '—';
    document.getElementById('cfg-init').textContent   = cfg.initial_balance ? '$' + fmt(cfg.initial_balance)          : '—';

    // Статус обучения
    const training = data.training || {};
    const tp = document.getElementById('training-progress');
    const tm = document.getElementById('training-msg');
    if (training.running) {
      tp.style.display = 'block';
      tm.textContent   = 'Обучение модели... Это может занять несколько минут.';
      document.getElementById('btn-train').disabled = true;
    } else {
      tp.style.display = 'none';
      document.getElementById('btn-train').disabled = false;
      if (training.result && !training._shown) {
        training._shown = true;
        const r = training.result;
        showToast(`Обучение завершено! CV AUC: ${(r.cv_auc_mean || 0).toFixed(4)}`, 'success');
      }
    }

  } catch (e) {
    console.error('Ошибка загрузки статуса:', e);
  }
}

function updatePortfolioCard(sim) {
  const container = document.getElementById('portfolio-positions');
  const slots     = document.getElementById('portfolio-slots');
  const positions = sim.positions || {};
  const keys      = Object.keys(positions);
  const maxPos    = sim.max_positions || 3;

  slots.textContent = `${keys.length} / ${maxPos} позиций`;

  if (keys.length === 0) {
    container.innerHTML = `
      <div class="empty-state" style="padding:18px;">
        <div class="empty-icon">📭</div>
        <p>Нет открытых позиций</p>
      </div>`;
    return;
  }

  container.innerHTML = keys.map(sym => {
    const pos = positions[sym];
    return `
      <div class="position-row" style="border-bottom:1px solid var(--border);padding:8px 0;display:flex;flex-direction:column;gap:4px;">
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <span style="font-weight:700;color:var(--blue-bright)">${sym}</span>
          <span style="font-size:11px;color:var(--text-muted)">×${(pos.units||0).toFixed(6)}</span>
        </div>
        <div style="display:flex;justify-content:space-between;font-size:12px;">
          <span style="color:var(--text-muted)">Вход: <span style="color:var(--text-primary)">$${fmtPrice(pos.entry_price)}</span></span>
          <span style="color:var(--red-bright)">SL $${fmtPrice(pos.stop_loss)}</span>
          <span style="color:var(--green-bright)">TP $${fmtPrice(pos.take_profit)}</span>
        </div>
      </div>`;
  }).join('');
}

// ── Сканер активов ────────────────────────────────────────────────────────────

async function runScan() {
  const btn = document.getElementById('btn-scan');
  btn.disabled    = true;
  btn.textContent = '⏳ Сканирование...';

  try {
    const res     = await fetch('/api/scan');
    const results = await res.json();

    if (!res.ok) {
      showToast('Ошибка скана: ' + (results.detail || '?'), 'error');
      return;
    }

    renderScannerTable(results);
    const el = document.getElementById('scan-time');
    if (el) el.textContent = 'обновлено ' + new Date().toLocaleTimeString('ru');
    showToast(`Скан завершён: ${results.length} активов`, 'info');
  } catch (e) {
    showToast('Ошибка сканера: ' + e.message, 'error');
  } finally {
    btn.disabled    = false;
    btn.textContent = '🔍 Сканировать';
  }
}

function renderScannerTable(results) {
  const tbody = document.getElementById('scanner-tbody');
  if (!results || !results.length) {
    tbody.innerHTML = `<tr><td colspan="8" style="text-align:center;padding:20px;color:var(--text-muted)">Нет данных</td></tr>`;
    return;
  }

  tbody.innerHTML = results.map(r => {
    const prob        = r.probability || 0;
    const probPct     = (prob * 100).toFixed(1);
    const probBar     = `<div style="display:inline-block;width:${Math.round(prob*60)}px;height:6px;background:${prob>=0.58?'var(--green-bright)':prob<=0.42?'var(--red-bright)':'var(--orange)'};border-radius:3px;vertical-align:middle;margin-right:6px;"></div>`;

    const signalBadge = {
      BUY:  '<span class="badge badge-tp" style="font-size:11px">▲ BUY</span>',
      SELL: '<span class="badge badge-sl" style="font-size:11px">▼ SELL</span>',
      HOLD: '<span class="badge badge-end" style="font-size:11px">— HOLD</span>',
    }[r.signal] || r.signal;

    const chg24  = r.change_24h || 0;
    const chg7   = r.change_7d  || 0;
    const clr24  = chg24 >= 0 ? 'var(--green-bright)' : 'var(--red-bright)';
    const clr7   = chg7  >= 0 ? 'var(--green-bright)' : 'var(--red-bright)';

    const rsi     = r.rsi || 50;
    const rsiClr  = rsi >= 70 ? 'var(--red-bright)' : rsi <= 30 ? 'var(--green-bright)' : 'var(--text-primary)';
    const volRatio= r.volume_ratio || 1;
    const volClr  = volRatio > 1.5 ? 'var(--orange)' : 'var(--text-muted)';

    return `<tr>
      <td style="font-weight:700;color:var(--blue-bright)">${r.symbol}</td>
      <td>$${fmtPrice(r.price)}</td>
      <td style="color:${clr24}">${chg24 >= 0 ? '+' : ''}${chg24.toFixed(2)}%</td>
      <td style="color:${clr7}">${chg7  >= 0 ? '+' : ''}${chg7.toFixed(2)}%</td>
      <td style="color:${rsiClr}">${rsi.toFixed(0)}</td>
      <td style="color:${volClr}">${volRatio.toFixed(2)}x</td>
      <td>${probBar}${probPct}%</td>
      <td>${signalBadge}</td>
    </tr>`;
  }).join('');
}

async function loadMetrics() {
  try {
    const isBacktest = (currentTab === 'backtest');
    const res  = await fetch(`/api/metrics?is_backtest=${isBacktest}`);
    const data = await res.json();

    if (data.error) return;

    const pnl    = data.total_pnl || 0;
    const pnlPct = ((pnl / 10000) * 100).toFixed(2);  // примерно

    const pnlEl = document.getElementById('m-pnl');
    pnlEl.textContent = (pnl >= 0 ? '+$' : '-$') + fmt(Math.abs(pnl));
    pnlEl.className   = 'metric-value ' + (pnl >= 0 ? 'positive' : 'negative');

    document.getElementById('m-pnl-pct').textContent =
      `${pnl >= 0 ? '+' : ''}${pnlPct}% · ${data.total_trades || 0} сделок`;

    const wr = data.win_rate || 0;
    const wrEl = document.getElementById('m-winrate');
    wrEl.textContent = (wr * 100).toFixed(1) + '%';
    wrEl.className   = 'metric-value ' + (wr > 0.5 ? 'positive' : wr < 0.4 ? 'negative' : 'neutral');

    document.getElementById('m-trades-count').textContent =
      `${data.winning_trades || 0}W / ${data.losing_trades || 0}L · PF: ${(data.profit_factor || 0).toFixed(2)}`;

    const sh = data.sharpe_ratio || 0;
    const shEl = document.getElementById('m-sharpe');
    shEl.textContent = sh.toFixed(3);
    shEl.className   = 'metric-value ' + (sh > 1 ? 'positive' : sh < 0 ? 'negative' : 'neutral');

    document.getElementById('m-maxdd').textContent =
      `Просадка: ${(data.max_drawdown_pct || 0).toFixed(2)}%`;

  } catch (e) {
    console.error('Ошибка метрик:', e);
  }
}

async function loadTrades() {
  try {
    const isBacktest = (currentTab === 'backtest');
    const res    = await fetch(`/api/trades?is_backtest=${isBacktest}&limit=50`);
    const trades = await res.json();

    const tbody = document.getElementById('trades-tbody');

    if (!trades || trades.length === 0) {
      tbody.innerHTML = `
        <tr><td colspan="10">
          <div class="empty-state">
            <div class="empty-icon">📋</div>
            <p>${isBacktest ? 'Запустите бэктест для отображения сделок' : 'Нет live-сделок'}</p>
          </div>
        </td></tr>
      `;
      return;
    }

    // Только закрытые сделки в таблице
    const closed = trades.filter(t => t.exit_time);
    if (closed.length === 0) {
      tbody.innerHTML = `
        <tr><td colspan="10">
          <div class="empty-state">
            <div class="empty-icon">🕐</div>
            <p>Нет закрытых сделок</p>
          </div>
        </td></tr>
      `;
      return;
    }

    tbody.innerHTML = closed.map((t, i) => {
      const pnl    = t.pnl    || 0;
      const pnlPct = t.pnl_pct || 0;
      const cls    = pnl >= 0 ? 'pnl-positive' : 'pnl-negative';
      const sign   = pnl >= 0 ? '+' : '';

      const reasonBadge = {
        'stop_loss':  '<span class="badge badge-sl">SL</span>',
        'take_profit':'<span class="badge badge-tp">TP</span>',
        'signal':     '<span class="badge badge-sig">Сигнал</span>',
        'end_of_data':'<span class="badge badge-end">Конец</span>',
      }[t.exit_reason] || t.exit_reason || '—';

      return `
        <tr>
          <td style="color:var(--text-muted)">${closed.length - i}</td>
          <td style="font-weight:700;color:var(--blue-bright)">${t.symbol || '—'}</td>
          <td>${fmtDt(t.entry_time)}</td>
          <td>$${fmtPrice(t.entry_price)}</td>
          <td>${fmtDt(t.exit_time)}</td>
          <td>$${fmtPrice(t.exit_price)}</td>
          <td class="${cls}">${sign}$${fmt(Math.abs(pnl))}</td>
          <td class="${cls}">${sign}${pnlPct.toFixed(2)}%</td>
          <td>${reasonBadge}</td>
          <td>$${fmt(t.balance_after || 0)}</td>
        </tr>
      `;
    }).join('');

    // Обновляем маркеры на графике (только бэктест, чтобы не перегружать)
    if (isBacktest) setTradeMarkers(closed);

  } catch (e) {
    console.error('Ошибка загрузки сделок:', e);
  }
}

// ── Управляющие функции ──────────────────────────────────────────────────────

async function trainModel() {
  document.getElementById('btn-train').disabled = true;
  document.getElementById('training-progress').style.display = 'block';
  document.getElementById('training-msg').textContent = 'Запуск обучения...';

  try {
    const res  = await fetch('/api/train', { method: 'POST' });
    const data = await res.json();
    if (res.status === 409) {
      showToast('Обучение уже запущено', 'info');
    } else {
      showToast('Обучение запущено! Подождите несколько минут...', 'info');
    }
  } catch (e) {
    showToast('Ошибка запуска обучения: ' + e.message, 'error');
    document.getElementById('training-progress').style.display = 'none';
    document.getElementById('btn-train').disabled = false;
  }
}

async function runBacktest() {
  const btn = document.getElementById('btn-backtest');
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span> Бэктест...';

  try {
    const res  = await fetch('/api/backtest', { method: 'POST' });
    const data = await res.json();

    if (!res.ok) {
      showToast('Ошибка бэктеста: ' + (data.detail || 'Неизвестная ошибка'), 'error');
      return;
    }

    const m = data.metrics || {};
    showToast(
      `Бэктест завершён! ${data.n_trades} сделок · ` +
      `Доходность: ${m.total_return_pct?.toFixed(2)}% · ` +
      `Win Rate: ${((m.win_rate || 0) * 100).toFixed(1)}%`,
      'success'
    );

    // Переключаемся на вкладку бэктеста и обновляем
    switchTab('backtest');
    loadMetrics();

  } catch (e) {
    showToast('Ошибка бэктеста: ' + e.message, 'error');
  } finally {
    btn.disabled = false;
    btn.innerHTML = '📊 Бэктест';
  }
}

async function startAgent() {
  try {
    const res  = await fetch('/api/start', { method: 'POST' });
    const data = await res.json();

    if (!res.ok) {
      showToast('Ошибка: ' + (data.detail || 'Неизвестная ошибка'), 'error');
      return;
    }

    showToast('Агент запущен! Session: ' + (data.session_id || ''), 'success');
    switchTab('live');
    loadStatus();

  } catch (e) {
    showToast('Ошибка запуска: ' + e.message, 'error');
  }
}

async function stopAgent() {
  try {
    await fetch('/api/stop', { method: 'POST' });
    showToast('Агент остановлен', 'info');
    loadStatus();
  } catch (e) {
    showToast('Ошибка: ' + e.message, 'error');
  }
}

// ── Форматирование ───────────────────────────────────────────────────────────

/** Форматирует число с разделителями тысяч, 2 знака */
function fmt(n) {
  if (n === null || n === undefined || isNaN(n)) return '—';
  return Number(n).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

/** Форматирует цену (до 6 знаков для крипто, 2 для акций) */
function fmtPrice(n) {
  if (n === null || n === undefined) return '—';
  const v = Number(n);
  if (v > 100) return v.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  return v.toFixed(6);
}

/** Форматирует дату/время */
function fmtDt(iso) {
  if (!iso) return '—';
  const d = new Date(iso);
  return d.toLocaleDateString('ru-RU', { month: '2-digit', day: '2-digit' }) + ' ' +
         d.toLocaleTimeString('ru-RU', { hour: '2-digit', minute: '2-digit' });
}

// ── Toast-уведомления ────────────────────────────────────────────────────────

function showToast(message, type = 'info', duration = 5000) {
  const container = document.getElementById('toast-container');
  const toast     = document.createElement('div');
  toast.className = `toast ${type}`;
  toast.textContent = message;
  container.appendChild(toast);

  setTimeout(() => {
    toast.style.opacity = '0';
    toast.style.transition = 'opacity 0.3s';
    setTimeout(() => toast.remove(), 300);
  }, duration);
}
