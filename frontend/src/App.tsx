import { useEffect, useMemo, useState } from 'react'
import {
  Activity, Bell, CalendarDays, ChevronDown, ChevronRight, CircleHelp,
  Crown, Fuel, LayoutDashboard, LogOut, Menu, MoreHorizontal,
  Package, Search, Settings, ShoppingCart, TrendingDown, TrendingUp, Users, Wallet,
  X, Zap, UserRound, BarChart3, BriefcaseBusiness,
  CircleAlert, CheckCircle2, ArrowUpRight, Droplets,
  Car, Camera, Cpu, RefreshCw, FileText, Printer, Copy, Sparkles, Code2
} from 'lucide-react'
import {
  Area, AreaChart, CartesianGrid, ResponsiveContainer,
  Tooltip, XAxis, YAxis
} from 'recharts'

type Page =
  | 'Dashboard'
  | 'Fuel Sales'
  | 'Inventory'
  | 'Customers'
  | 'Employees'
  | 'Reports'
  | 'Expenses'
  | 'Settings'
  | 'Vehicle & Plate Analytics'
  | 'Camera Management'
  | 'Model Training'

type ViewMode = 'by-date' | 'plates-only' | 'all-days'

interface DayEntry {
  day_key: string
  month: string
  day: string
  label: string
  report_url?: string
  clip_count?: number
  total_customers: number
  plates_read_count: number
  clips?: any[]
}

const nav: { name: Page | 'Notifications'; icon: any }[] = [
  { name: 'Dashboard', icon: LayoutDashboard },
  { name: 'Fuel Sales', icon: Fuel },
  { name: 'Inventory', icon: Package },
  { name: 'Customers', icon: Users },
  { name: 'Employees', icon: BriefcaseBusiness },
  { name: 'Reports', icon: BarChart3 },
  { name: 'Expenses', icon: Wallet },
  { name: 'Vehicle & Plate Analytics', icon: Car },
  { name: 'Camera Management', icon: Camera },
  { name: 'Model Training', icon: Cpu },
  { name: 'Settings', icon: Settings },
  { name: 'Notifications', icon: Bell }
]

const weekly = [
  { day: 'Mon', sales: 780, revenue: 510 }, { day: 'Tue', sales: 920, revenue: 640 }, { day: 'Wed', sales: 860, revenue: 590 },
  { day: 'Thu', sales: 1120, revenue: 780 }, { day: 'Fri', sales: 1040, revenue: 730 }, { day: 'Sat', sales: 1380, revenue: 930 }, { day: 'Sun', sales: 1285, revenue: 890 }
]
const monthly = [
  { day: 'W1', sales: 690, revenue: 460 }, { day: 'W2', sales: 940, revenue: 650 }, { day: 'W3', sales: 1120, revenue: 770 },
  { day: 'W4', sales: 1285, revenue: 890 }
]
const transactions = [
  { time: '10:42 AM', fuel: 'Premium', qty: '42.5 L', amount: 'PKR 12,750', method: 'Card', color: 'violet' },
  { time: '10:36 AM', fuel: 'Petrol', qty: '35.0 L', amount: 'PKR 9,450', method: 'Cash', color: 'blue' },
  { time: '10:21 AM', fuel: 'Diesel', qty: '60.0 L', amount: 'PKR 18,600', method: 'Card', color: 'amber' },
  { time: '10:08 AM', fuel: 'Super', qty: '28.0 L', amount: 'PKR 7,840', method: 'Wallet', color: 'green' }
]
const fallbackRecords = [
  { id: 1, track_id: 1, customer_name: 'Customer #1 (Track 1)', plate: 'KHI-4821', car_number: 'KHI-4821', car_model: 'Honda Vezel', vehicle_type: 'Honda Vezel', color: 'White', pump: 'Pump 01', fuel_est: '32 frames', confidence: '96.4%', time: '10:41 AM', last_seen: 'Today, 10:41 AM', visits: 32, total_litres: '410 L', status: 'Verified' },
  { id: 2, track_id: 2, customer_name: 'Customer #2 (Track 2)', plate: 'LEA-9034', car_number: 'LEA-9034', car_model: 'Honda Vezel', vehicle_type: 'Honda Vezel', color: 'Silver', pump: 'Pump 02', fuel_est: '48 frames', confidence: '94.1%', time: '10:35 AM', last_seen: 'Today, 10:35 AM', visits: 48, total_litres: '365 L', status: 'Verified' },
  { id: 3, track_id: 3, customer_name: 'Customer #3 (Track 3)', plate: 'ICT-1172', car_number: 'ICT-1172', car_model: 'Toyota Corolla Hybrid', vehicle_type: 'Toyota Corolla Hybrid', color: 'Grey', pump: 'Pump 03', fuel_est: '25 frames', confidence: '91.8%', time: '10:20 AM', last_seen: 'Today, 10:20 AM', visits: 25, total_litres: '112 L', status: 'Flagged' }
]
const fallbackCameras = [
  { id: 'CAM-01', name: 'Bay 1 & 2 Entrance', rtsp: 'rtsp://192.168.1.101:554/stream1', fps: 24, status: 'Online' },
  { id: 'CAM-02', name: 'Diesel Island Forecourt', rtsp: 'rtsp://192.168.1.102:554/stream1', fps: 20, status: 'Online' },
  { id: 'CAM-03', name: 'Exit Lane ANPR', rtsp: 'rtsp://192.168.1.103:554/stream1', fps: 30, status: 'Online' }
]

const API_BASE = 'http://localhost:8000'
const money = (n: number) => 'PKR ' + n.toLocaleString('en-PK')

const DEFAULT_REPORT_PROMPT = `You are a FuelPro Station Operations & Computer Vision Analyst.
Using the provided JSON telemetry report for a station date, write a clear, thorough, and well-structured professional daily report with these exact sections:
1. Executive Summary — Highlight total distinct customers, vehicles detected, primary data source, and overall forecourt activity.
2. Vehicle Model & Fleet Mix — Break down every car model count, percentage share, and what that implies for bay throughput and fuel demand.
3. License Plate (ANPR) Readability Audit — Report plates read vs. unread, plate capture rate (%), and camera angle/lighting/occlusion reasons for unread plates.
4. Track Stability & Frame Observations — Summarize track durations (frames seen), confidence levels, and any multi-visit or stationary dwell patterns.
5. Actionable Station & ML Recommendations — Give concrete steps for forecourt staffing/operations and model/OCR dataset improvements.`

function mapVehicles(rawVehicles: any[]) {
  return rawVehicles.map((v: any, idx: number) => ({
    id: v.track_id ?? v.id ?? idx + 1,
    track_id: v.track_id ?? idx + 1,
    customer_name: v.customer_name || `Customer #${idx + 1} (Track ${v.track_id ?? idx + 1})`,
    car_model: v.car_model || v.vehicle_type || 'Vehicle',
    vehicle_type: v.car_model || v.vehicle_type || 'Vehicle',
    color: v.color || 'Tracked',
    plate: v.car_number || v.plate || 'Unread',
    car_number: v.car_number || '',
    owner: v.customer_name || `Track #${v.track_id ?? idx + 1}`,
    pump: v.pump || `Pump 0${(idx % 4) + 1}`,
    fuel_est: v.fuel_est || `${v.frames_seen ?? 1} frames`,
    confidence: v.confidence || (v.model_confidence_max ? `${Math.round(Number(v.model_confidence_max) * 100)}%` : '—'),
    time: v.last_seen || v.time || 'Just now',
    last_seen: v.last_seen || 'Just now',
    visits: v.frames_seen ?? 1,
    total_litres: v.total_litres || '—',
    status: v.car_number ? 'Verified' : 'Tracked'
  }))
}

function buildStructuredReportSections(params: {
  selectedDayLabel: string
  dayReport: any
  records: any[]
  modelCounts: Record<string, number>
  totalCustomers: number
  platesRead: number
  focusAngle: string
}) {
  const { selectedDayLabel, dayReport, records, modelCounts, totalCustomers, platesRead, focusAngle } = params
  const vehiclesDetected = Number(dayReport?.vehicles_detected ?? totalCustomers)
  const unreadCount = Math.max(0, totalCustomers - platesRead)
  const plateRate = totalCustomers > 0 ? Math.round((platesRead / totalCustomers) * 100) : 0
  const source = dayReport?.video_source || 'Recorded / Live Feed'
  const totalFrames = records.reduce((acc, r) => acc + (Number(r.visits) || 0), 0)
  const avgFrames = records.length > 0 ? (totalFrames / records.length).toFixed(1) : '0.0'

  const entries = Object.entries(modelCounts).sort((a, b) => b[1] - a[1])
  const modelTotal = entries.reduce((sum, [, c]) => sum + Number(c || 0), 0) || totalCustomers || 1

  const executiveSummary =
    `On ${selectedDayLabel} (source: ${source}), the FuelPro telemetry pipeline recorded ${totalCustomers} distinct customer visit${totalCustomers === 1 ? '' : 's'} across ${vehiclesDetected} detected vehicle${vehiclesDetected === 1 ? '' : 's'}. ` +
    `A total of ${totalFrames} tracked frames were analyzed (average ${avgFrames} frames per vehicle), with ${platesRead} license plate${platesRead === 1 ? '' : 's'} successfully decoded (${plateRate}% read rate). ` +
    (focusAngle.trim() ? `Focus lens applied: ${focusAngle.trim()}.` : 'Standard daily station operations review applied.')

  const fleetMixBullets = entries.length
    ? entries.map(([model, count]) => {
        const pct = Math.round((Number(count) / modelTotal) * 100)
        return `${model}: ${count} vehicle${Number(count) === 1 ? '' : 's'} (${pct}% of classified fleet) — monitor bay allocation and typical refueling volume for ${model} drivers.`
      })
    : ['No car model breakdown dictionary was present in this report; individual tracked vehicles are listed in the customer ledger below.']

  const plateAuditBullets = [
    `Plates Read: ${platesRead} of ${totalCustomers} tracked customers (${plateRate}% capture rate).`,
    `Plates Unread / Pending OCR: ${unreadCount} vehicle${unreadCount === 1 ? '' : 's'} (${100 - plateRate}%). Unread plates commonly occur when vehicles enter at oblique angles, partial bumper occlusion blocks the plate region, or motion/lighting reduces character contrast.`,
    platesRead === 0
      ? 'Because 0 plates were read on this run, verify plate detector confidence thresholds, camera zoom/alignment on entry lanes, and OCR crop resolution before relying on automated plate lookup.'
      : 'Verified plates can be cross-referenced against repeat-customer visit logs to identify regular commuters and fleet accounts.'
  ]

  const trackingBullets = [
    `Total Tracked Frames: ${totalFrames} frames across ${records.length} logged track${records.length === 1 ? '' : 's'} (mean ${avgFrames} frames/track).`,
    records.length > 0
      ? `Track IDs are kept separate per distinct vehicle detection so multiple cars of the same model are never merged into a single customer count.`
      : 'No granular per-track array was returned inside this JSON payload; summary metrics above reflect the top-level report totals.'
  ]

  const recommendations = [
    'Keep per-date JSON snapshots (report_<Month>_<DD>.json) archived alongside clips_index.json so multi-day trends can be audited side by side.',
    unreadCount > 0
      ? 'Capture higher-resolution plate crops when a tracked vehicle dwells near a pump or entry lane and re-run OCR across peak-sharpness frames.'
      : 'Maintain current ANPR camera framing and periodically audit low-confidence plate reads.',
    'Pair customer visit counts and car model mix with fuel dispenser/pos logs to estimate average litres dispensed per vehicle class.'
  ]

  return {
    executiveSummary,
    fleetMixBullets,
    plateAuditBullets,
    trackingBullets,
    recommendations,
    plateRate,
    unreadCount,
    totalFrames,
    avgFrames
  }
}

function App() {
  const [page, setPage] = useState<Page>('Dashboard')
  const [mobileOpen, setMobileOpen] = useState(false)
  const [period, setPeriod] = useState('Last 7 Days')
  const [search, setSearch] = useState('')
  const [searchOpen, setSearchOpen] = useState(false)
  const [noticeOpen, setNoticeOpen] = useState(false)
  const [profileOpen, setProfileOpen] = useState(false)
  const [modal, setModal] = useState('')
  const [toast, setToast] = useState('')
  const [saleQty, setSaleQty] = useState('25')
  const [saleFuel, setSaleFuel] = useState('Petrol')
  const [saleMethod, setSaleMethod] = useState('Cash')
  const [stock, setStock] = useState([68, 75, 52, 90])

  const [daysList, setDaysList] = useState<DayEntry[]>([])
  const [selectedDayKey, setSelectedDayKey] = useState<string>('')
  const [viewMode, setViewMode] = useState<ViewMode>('by-date')
  const [modelFilter, setModelFilter] = useState<string>('ALL')
  const [dayReport, setDayReport] = useState<any>(null)

  const [records, setRecords] = useState<any[]>(fallbackRecords)
  const [cameras, setCameras] = useState<any[]>(fallbackCameras)
  const [customerCount, setCustomerCount] = useState<number>(324)
  const [platesReadCount, setPlatesReadCount] = useState<number>(0)
  const [modelCounts, setModelCounts] = useState<Record<string, number>>({})
  const [activeSourceName, setActiveSourceName] = useState<string>('Default')
  const [trainingJob, setTrainingJob] = useState({ model: 'YOLOv8n Plate + Vehicle', epochs: 50, status: 'Idle', progress: 0 })

  const chartData = period === 'Last 30 Days' ? monthly : weekly
  const salePrice = saleFuel === 'Diesel' ? 310 : saleFuel === 'Premium' ? 325 : saleFuel === 'Super' ? 295 : 270
  const filtered = useMemo(() => transactions.filter(t => (t.fuel + ' ' + t.method + ' ' + t.amount).toLowerCase().includes(search.toLowerCase())), [search])
  const flash = (s: string) => { setToast(s); window.setTimeout(() => setToast(''), 2600) }
  const go = (p: Page) => { setPage(p); setMobileOpen(false); setSearchOpen(false) }
  const recordSale = () => { setModal(''); flash(`Sale recorded: ${saleQty} L ${saleFuel}`) }

  const aiPages: Page[] = ['Vehicle & Plate Analytics', 'Camera Management', 'Model Training']

  const applyReportPayload = (summary: any, fallbackLabel?: string) => {
    const rawList = Array.isArray(summary?.vehicles)
      ? summary.vehicles
      : Array.isArray(summary?.detections)
        ? summary.detections
        : []
    const mapped = mapVehicles(rawList)
    setDayReport(summary)
    setRecords(mapped)
    setCustomerCount(Number(summary?.total_customers ?? mapped.length))
    setPlatesReadCount(Number(summary?.plates_read_count ?? mapped.filter((r: any) => r.car_number).length))
    setModelCounts(summary?.count_by_car_model || {})
    setActiveSourceName(summary?.video_source || fallbackLabel || 'Date Report')
  }

  const loadDayReport = async (dayEntry?: DayEntry, preferredKey?: string) => {
    const stamp = Date.now()
    const key = dayEntry?.day_key || preferredKey || ''
    const parts = key.split('/')
    const m = dayEntry?.month || parts[0]
    const d = dayEntry?.day ? String(dayEntry.day).padStart(2, '0') : parts[1]?.padStart(2, '0')
    const url = dayEntry?.report_url || (m && d ? `/reports/report_${m}_${d}.json` : '/reports/dashboard_summary.json')

    try {
      const res = await fetch(`${url}?t=${stamp}`, { cache: 'no-store' })
      if (res.ok) {
        const data = await res.json()
        applyReportPayload(data, dayEntry?.label || key)
        return
      }
    } catch {
      // Fallback below
    }

    try {
      const sumRes = await fetch(`/reports/dashboard_summary.json?t=${stamp}`, { cache: 'no-store' })
      if (sumRes.ok) {
        const sumData = await sumRes.json()
        applyReportPayload(sumData, dayEntry?.label || key)
      }
    } catch {
      // Keep current state
    }
  }

  const loadPipelineData = async (overrideDayKey?: string) => {
    const stamp = Date.now()
    let loadedDays: DayEntry[] = []

    try {
      const idxRes = await fetch(`/reports/clips_index.json?t=${stamp}`, { cache: 'no-store' })
      if (idxRes.ok) {
        const idxJson = await idxRes.json()
        loadedDays = Array.isArray(idxJson?.days) ? idxJson.days : []
        setDaysList(loadedDays)
      }
    } catch {
      // No index yet
    }

    const targetKey = overrideDayKey || selectedDayKey || loadedDays[0]?.day_key || ''
    if (targetKey) {
      setSelectedDayKey(targetKey)
      const matchedDay = loadedDays.find(item => item.day_key === targetKey)
      await loadDayReport(matchedDay, targetKey)
    } else {
      try {
        const apiRes = await fetch(`${API_BASE}/api/summary`)
        if (apiRes.ok) {
          applyReportPayload(await apiRes.json())
          return
        }
      } catch {
        // Fallback to static summary
      }
      try {
        const pubRes = await fetch(`/reports/dashboard_summary.json?t=${stamp}`, { cache: 'no-store' })
        if (pubRes.ok) {
          applyReportPayload(await pubRes.json())
        }
      } catch {
        // Keep fallbacks
      }
    }

    try {
      const camRes = await fetch(`${API_BASE}/api/cameras`)
      if (camRes.ok) {
        const cams = await camRes.json()
        if (Array.isArray(cams) && cams.length) setCameras(cams)
      }
    } catch {
      // Keep fallback cameras
    }
  }

  const handleSelectDay = async (dayKey: string) => {
    setSelectedDayKey(dayKey)
    setModelFilter('ALL')
    setViewMode('by-date')
    const matchedDay = daysList.find(item => item.day_key === dayKey)
    await loadDayReport(matchedDay, dayKey)
  }

  useEffect(() => {
    loadPipelineData()
  }, [])

  const selectedDayObj = useMemo(
    () => daysList.find(d => d.day_key === selectedDayKey) || null,
    [daysList, selectedDayKey]
  )

  const filteredRecords = useMemo(() => {
    return records.filter(item => {
      if (viewMode === 'plates-only' && !item.car_number) return false
      if (modelFilter !== 'ALL' && item.car_model !== modelFilter) return false
      return true
    })
  }, [records, viewMode, modelFilter])

  return (
    <div className="app-shell">
      {mobileOpen && <div className="mobile-scrim" onClick={() => setMobileOpen(false)} />}
      <aside className={`sidebar ${mobileOpen ? 'sidebar-open' : ''}`}>
        <div className="brand">
          <div className="brand-mark"><Fuel size={23} /><span /></div>
          <div><b>FUEL<span>PRO</span></b><small>STATION MANAGER</small></div>
          <button className="mobile-close" onClick={() => setMobileOpen(false)}><X size={18} /></button>
        </div>
        <div className="workspace-label">WORKSPACE</div>
        <nav>
          {nav.map(({ name, icon: Icon }) => (
            <button
              key={name}
              onClick={() => name === 'Notifications' ? setNoticeOpen(!noticeOpen) : go(name as Page)}
              className={`nav-link ${page === name ? 'active' : ''}`}
            >
              <Icon size={18} />
              <span>{name}</span>
              {name === 'Notifications' && <i className="nav-count">3</i>}
              {page === name && <span className="active-dot" />}
            </button>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <div className="help-link"><CircleHelp size={17} /><span>Help & Support</span><ArrowUpRight size={14} /></div>
          <div className="upgrade-card">
            <div className="upgrade-icon"><Crown size={17} /></div>
            <b>Unlock more with Pro</b>
            <p>Get smarter insights and grow your station.</p>
            <button onClick={() => setModal('upgrade')}>Explore plans <ArrowUpRight size={14} /></button>
          </div>
          <div className="side-user">
            <div className="avatar">AK</div>
            <div><b>Ahmed Khan</b><small>Station Owner</small></div>
            <MoreHorizontal size={18} />
          </div>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="top-left">
            <button className="menu-btn" onClick={() => setMobileOpen(true)}><Menu /></button>
            <div className="crumb">Workspace <ChevronRight size={14} /> <b>{page}</b></div>
          </div>
          <div className="top-actions">
            <button className="secondary-btn" onClick={() => { loadPipelineData(); flash('Synced date reports') }}>
              <RefreshCw size={14} /> Sync Date Reports
            </button>
            <div className={`search-wrap ${searchOpen ? 'search-expanded' : ''}`}>
              <Search size={17} />
              <input value={search} onFocus={() => setSearchOpen(true)} onChange={e => setSearch(e.target.value)} placeholder="Search anything..." />
              {search && <button onClick={() => setSearch('')}><X size={14} /></button>}
              <kbd>⌘ K</kbd>
            </div>
            <div className="top-pop">
              <button className="icon-btn notification-btn" onClick={() => setNoticeOpen(!noticeOpen)}><Bell size={18} /><i /></button>
              {noticeOpen && (
                <div className="popover notification-pop">
                  <div className="popover-head"><b>Notifications</b><span>3 new</span></div>
                  <div className="pop-row"><CircleAlert className="red" size={17} /><div><b>Premium stock is running low</b><small>Tank level has dropped below 10% · 8m ago</small></div></div>
                  <div className="pop-row"><Users className="blue" size={17} /><div><b>New customer registered</b><small>Ali Raza joined your loyalty program · 1h ago</small></div></div>
                  <div className="pop-row"><CheckCircle2 className="green" size={17} /><div><b>Daily report is ready</b><small>Your sales report has been generated · 2h ago</small></div></div>
                  <button className="popover-foot" onClick={() => { go('Reports'); setNoticeOpen(false) }}>View all notifications</button>
                </div>
              )}
            </div>
            <div className="top-pop">
              <button className="profile-trigger" onClick={() => setProfileOpen(!profileOpen)}>
                <div className="avatar">AK</div>
                <span><b>Ahmed Khan</b><small>Owner account</small></span>
                <ChevronDown size={15} />
              </button>
              {profileOpen && (
                <div className="popover profile-pop">
                  <button onClick={() => { go('Settings'); setProfileOpen(false) }}><UserRound size={16} /> My profile</button>
                  <button onClick={() => { go('Settings'); setProfileOpen(false) }}><Settings size={16} /> Account settings</button>
                  <button onClick={() => flash('You are securely signed out in this demo.')}><LogOut size={16} /> Sign out</button>
                </div>
              )}
            </div>
          </div>
        </header>

        <div className="page-content">
          {page === 'Dashboard' ? (
            <Dashboard
              period={period} setPeriod={setPeriod} chartData={chartData}
              setModal={setModal} go={go} filtered={filtered} stock={stock}
              customerCount={customerCount} platesReadCount={platesReadCount}
              detections={filteredRecords} allDetectionsCount={records.length}
              modelCounts={modelCounts} daysList={daysList}
              selectedDayKey={selectedDayKey} selectedDayLabel={dayReport?.day_label || selectedDayObj?.label || 'All Data'}
              activeSourceName={activeSourceName} viewMode={viewMode} setViewMode={setViewMode}
              modelFilter={modelFilter} setModelFilter={setModelFilter}
              onSelectDay={handleSelectDay}
            />
          ) : page === 'Reports' ? (
            <ReportsView
              daysList={daysList}
              selectedDayKey={selectedDayKey}
              selectedDayLabel={dayReport?.day_label || selectedDayObj?.label || 'All Data'}
              dayReport={dayReport}
              records={records}
              modelCounts={modelCounts}
              onSelectDay={handleSelectDay}
              onRefresh={() => loadPipelineData()}
              flash={flash}
              go={go}
            />
          ) : aiPages.includes(page) ? (
            <AiModulePage
              page={page} search={search} flash={flash} go={go}
              records={records} cameras={cameras} setCameras={setCameras}
              customerCount={customerCount} platesReadCount={platesReadCount}
              modelCounts={modelCounts} daysList={daysList} selectedDayKey={selectedDayKey}
              selectedDayLabel={dayReport?.day_label || selectedDayObj?.label || 'All Data'}
              onSelectDay={handleSelectDay} onRefresh={() => loadPipelineData()}
              trainingJob={trainingJob} setTrainingJob={setTrainingJob}
            />
          ) : (
            <div className="panel">
              <h3>{page}</h3>
              <p>Open <b>Reports</b> for the full per-date report or <b>Vehicle & Plate Analytics</b> for tracked vehicles and plates.</p>
              <button className="primary-btn" onClick={() => go('Reports')}>Open Full Reports</button>
            </div>
          )}
          <footer className="footer">
            <span>© 2026 FuelPro Technologies</span>
            <span><i /> All systems operational</span>
            <span>Privacy · Support · Documentation</span>
          </footer>
        </div>
      </main>

      {modal && (
        <div className="modal-backdrop" onClick={() => setModal('')}>
          <div className="modal" onClick={e => e.stopPropagation()}>
            <div className="modal-head">
              <div>
                <small>FUELPRO WORKSPACE</small>
                <h3>{modal === 'sale' ? 'Record a fuel sale' : modal === 'stock' ? 'Update fuel stock' : modal === 'customer' ? 'Add a new customer' : 'Upgrade your station'}</h3>
              </div>
              <button className="icon-btn" onClick={() => setModal('')}><X size={18} /></button>
            </div>
            {modal === 'sale' ? (
              <div className="form-grid">
                <label>Fuel type<select value={saleFuel} onChange={e => setSaleFuel(e.target.value)}><option>Petrol</option><option>Diesel</option><option>Super</option><option>Premium</option></select></label>
                <label>Pump number<select><option>Pump 01</option><option>Pump 02</option><option>Pump 03</option><option>Pump 04</option></select></label>
                <label>Quantity (litres)<input type="number" min="1" value={saleQty} onChange={e => setSaleQty(e.target.value)} /></label>
                <label>Payment method<select value={saleMethod} onChange={e => setSaleMethod(e.target.value)}><option>Cash</option><option>Card</option><option>Mobile wallet</option><option>Credit</option></select></label>
                <div className="total-box"><span>Estimated total</span><b>{money(Math.max(0, Number(saleQty) || 0) * salePrice)}</b><small>{salePrice} PKR / litre · Tax inclusive</small></div>
                <button className="primary-btn full" onClick={recordSale}>Confirm sale <ArrowUpRight size={16} /></button>
              </div>
            ) : modal === 'stock' ? (
              <div className="form-grid">
                <label>Fuel type<select><option>Petrol</option><option>Diesel</option><option>Super</option><option>Premium</option></select></label>
                <label>Adjustment (litres)<input type="number" placeholder="Enter quantity" /></label>
                <label>Adjustment type<select><option>Supplier delivery</option><option>Stock correction</option><option>Transfer</option></select></label>
                <button className="primary-btn full" onClick={() => { setModal(''); flash('Inventory adjustment saved.') }}>Save stock update</button>
              </div>
            ) : modal === 'customer' ? (
              <div className="form-grid">
                <label>Customer name<input placeholder="Full name" /></label>
                <label>Phone number<input placeholder="+92 3xx xxxxxxx" /></label>
                <label>Email address<input placeholder="name@example.com" /></label>
                <label>Customer type<select><option>Retail</option><option>Corporate</option><option>Fleet</option></select></label>
                <button className="primary-btn full" onClick={() => { setModal(''); flash('Customer profile created.') }}>Create customer</button>
              </div>
            ) : (
              <div className="upgrade-content">
                <div className="upgrade-big"><Crown size={28} /></div>
                <h4>Make every litre count.</h4>
                <p>Unlock advanced analytics, multi-station reporting, automated stock alerts and priority support.</p>
                <button className="primary-btn full" onClick={() => { setModal(''); flash('Thanks! Our team will be in touch.') }}>Request a demo</button>
              </div>
            )}
          </div>
        </div>
      )}
      {toast && <div className="toast"><CheckCircle2 size={17} />{toast}</div>}
    </div>
  )
}

function Dashboard({
  period, setPeriod, chartData, setModal, go, filtered, stock,
  customerCount, platesReadCount, detections, allDetectionsCount,
  modelCounts, daysList, selectedDayKey, selectedDayLabel,
  activeSourceName, viewMode, setViewMode, modelFilter, setModelFilter, onSelectDay
}: {
  period: string, setPeriod: (s: string) => void, chartData: any[], setModal: (s: string) => void,
  go: (p: Page) => void, filtered: any[], stock: number[],
  customerCount: number, platesReadCount: number, detections: any[], allDetectionsCount: number,
  modelCounts: Record<string, number>, daysList: DayEntry[], selectedDayKey: string,
  selectedDayLabel: string, activeSourceName: string, viewMode: ViewMode,
  setViewMode: (m: ViewMode) => void, modelFilter: string, setModelFilter: (m: string) => void,
  onSelectDay: (dayKey: string) => void
}) {
  const stats = [
    { title: 'Total Fuel Sold Today', value: '12,850', unit: 'LITRES', change: '+8.5%', up: true, icon: Fuel, color: 'blue', data: [5, 8, 6, 10, 8, 13, 11, 15] },
    { title: 'Total Revenue Today', value: '720,500', unit: 'PKR', change: '+10.2%', up: true, icon: Wallet, color: 'green', data: [5, 6, 5, 9, 8, 11, 10, 15] },
    { title: 'Current Fuel Stock', value: '8,920', unit: 'LITRES', change: '-2.1%', up: false, icon: Package, color: 'purple', data: [14, 12, 13, 10, 11, 9, 8, 7] },
    { title: `Customers (${selectedDayLabel})`, value: customerCount.toLocaleString(), unit: 'CUSTOMERS', change: '+12.3%', up: true, icon: Users, color: 'orange', data: [4, 5, 5, 7, 8, 7, 11, 14] }
  ]
  const fuels = [
    { name: 'Petrol', amount: '3,420 L', pct: stock[0], color: 'blue' },
    { name: 'Diesel', amount: '2,850 L', pct: stock[1], color: 'green' },
    { name: 'Super', amount: '1,450 L', pct: stock[2], color: 'orange' },
    { name: 'Premium', amount: '1,200 L', pct: stock[3], color: 'purple' }
  ]
  const topModelsText = Object.entries(modelCounts).length
    ? Object.entries(modelCounts).map(([k, v]) => `${k}: ${v}`).join(' · ')
    : 'Separate track IDs active'
  const modelOptions = ['ALL', ...Object.keys(modelCounts)]

  return (
    <>
      <section className="welcome-row">
        <div>
          <div className="eyebrow"><span /> DATE TELEMETRY · {selectedDayLabel.toUpperCase()} <span className="eyebrow-line" /></div>
          <h1>Welcome back, Ahmed <span>✦</span></h1>
          <p>Viewing date report for <b>{selectedDayLabel}</b> · Source: <b>{activeSourceName}</b></p>
        </div>
        <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 10 }}>
          {daysList.length > 0 ? (
            <select
              aria-label="Select Date Folder"
              className="date-chip"
              value={selectedDayKey}
              onChange={e => onSelectDay(e.target.value)}
            >
              {daysList.map(d => (
                <option key={d.day_key} value={d.day_key}>
                  {d.label} ({d.total_customers} customers)
                </option>
              ))}
            </select>
          ) : (
            <button className="date-chip"><CalendarDays size={15} /> {selectedDayLabel} <ChevronDown size={14} /></button>
          )}

          <select
            aria-label="Select Report View Mode"
            className="period-select"
            value={viewMode}
            onChange={e => setViewMode(e.target.value as ViewMode)}
          >
            <option value="by-date">Date Report ({selectedDayLabel})</option>
            <option value="plates-only">Plates Read Only ({platesReadCount})</option>
            <option value="all-days">All Dates Summary ({daysList.length})</option>
          </select>

          {viewMode !== 'all-days' && modelOptions.length > 1 && (
            <select
              aria-label="Filter by car model"
              className="period-select"
              value={modelFilter}
              onChange={e => setModelFilter(e.target.value)}
            >
              {modelOptions.map(m => (
                <option key={m} value={m}>
                  {m === 'ALL' ? `All Models (${allDetectionsCount})` : `${m} (${modelCounts[m] ?? 0})`}
                </option>
              ))}
            </select>
          )}

          <button className="secondary-btn" onClick={() => go('Reports')}>
            Full Report Page <ArrowUpRight size={14} />
          </button>
        </div>
      </section>

      <section className="hero">
        <div className="hero-image" />
        <div className="hero-overlay" />
        <div className="hero-content">
          <div className="hero-tag"><span /> DATE REPORT · {selectedDayLabel.toUpperCase()}</div>
          <h2>Powering every<br /><em>journey forward.</em></h2>
          <p>Customers on {selectedDayLabel}: <b>{customerCount}</b> · Plates read: <b>{platesReadCount}</b> · {topModelsText}</p>
          <button onClick={() => go('Reports')}>Open whole date report <ArrowUpRight size={15} /></button>
        </div>
        <div className="hero-bottom"><span><i /> STATION ONLINE</span><span>FUELPRO · KARACHI CENTRAL</span></div>
        <div className="hero-float">
          <div className="float-icon"><Activity size={17} /></div>
          <div><small>CUSTOMERS ({selectedDayLabel})</small><b>{customerCount} <span>distinct visits</span></b></div>
          <TrendingUp size={20} />
        </div>
      </section>

      <section className="stat-grid">
        {stats.map(({ title, value, unit, change, up, icon: Icon, color, data }) => (
          <div className="stat-card" key={title}>
            <div className="stat-top">
              <div className={`stat-icon ${color}`}><Icon size={18} /></div>
              <button className="dots"><MoreHorizontal size={18} /></button>
            </div>
            <div className="stat-label">{title}</div>
            <div className="stat-value">{value}<small>{unit}</small></div>
            <div className="stat-bottom">
              <span className={up ? 'positive' : 'negative'}>{up ? <TrendingUp size={13} /> : <TrendingDown size={13} />} {change}</span>
              <span>vs yesterday</span>
              <div className="spark">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={data.map((v, i) => ({ v, i }))}>
                    <Area dataKey="v" type="monotone" stroke={color === 'blue' ? '#49a5ff' : color === 'green' ? '#35c98b' : color === 'purple' ? '#a78bfa' : '#f5a94b'} fillOpacity={.12} fill="#4c9bff" strokeWidth={1.8} />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        ))}
      </section>

      <section className="dashboard-grid">
        <div className="panel sales-panel">
          <div className="panel-head">
            <div>
              <div className="panel-kicker">DATE REPORT · {selectedDayLabel.toUpperCase()}</div>
              <h3>{viewMode === 'all-days' ? 'All archived dates summary' : `Tracked customers — ${selectedDayLabel}`}</h3>
              <p>{topModelsText}</p>
            </div>
            <select className="period-select" value={period} onChange={e => setPeriod(e.target.value)}>
              <option>Last 7 Days</option>
              <option>Last 30 Days</option>
              <option>This Year</option>
            </select>
          </div>

          <div className="chart-legend">
            <span><i className="legend-blue" /> Customers <b>{customerCount}</b></span>
            <span><i className="legend-green" /> Shown Rows <b>{detections.length}</b></span>
          </div>

          {viewMode === 'all-days' ? (
            <div className="table-wrap" style={{ marginBottom: 10 }}>
              <table>
                <thead><tr><th>DATE</th><th>SOURCES</th><th>CUSTOMERS</th><th>PLATES READ</th></tr></thead>
                <tbody>
                  {daysList.length === 0 ? (
                    <tr><td colSpan={4}>No date reports generated yet.</td></tr>
                  ) : (
                    daysList.map(d => (
                      <tr key={d.day_key} onClick={() => onSelectDay(d.day_key)} style={{ cursor: 'pointer' }}>
                        <td><b>{d.label}</b></td>
                        <td>{d.clip_count ?? 1}</td>
                        <td>{d.total_customers}</td>
                        <td>{d.plates_read_count}</td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="table-wrap" style={{ marginBottom: 10 }}>
              <table>
                <thead><tr><th>CUSTOMER</th><th>MODEL</th><th>PLATE</th><th>FRAMES</th></tr></thead>
                <tbody>
                  {detections.length === 0 ? (
                    <tr><td colSpan={4}>No vehicles match this date or filter.</td></tr>
                  ) : (
                    detections.map((item: any, idx: number) => (
                      <tr key={item.id ?? idx}>
                        <td>{item.customer_name}</td>
                        <td>{item.car_model}</td>
                        <td>{item.car_number || 'Unread'}</td>
                        <td>{item.visits}</td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          )}

          <div className="main-chart" style={{ height: 140 }}>
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={chartData} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
                <CartesianGrid stroke="#23334a" strokeDasharray="3 5" vertical={false} />
                <XAxis dataKey="day" tick={{ fill: '#71839a', fontSize: 11 }} axisLine={false} tickLine={false} />
                <YAxis tick={{ fill: '#71839a', fontSize: 10 }} axisLine={false} tickLine={false} />
                <Tooltip contentStyle={{ background: '#101f33', border: '1px solid #293d58', borderRadius: 10, color: '#eaf2ff' }} />
                <Area dataKey="sales" name="Fuel sales (L)" type="monotone" stroke="#4b9fff" strokeWidth={2} fillOpacity={0.15} fill="#3997ff" />
              </AreaChart>
            </ResponsiveContainer>
          </div>
          <div className="chart-foot">
            <span><i /> Date report: <b>{selectedDayLabel}</b></span>
            <button onClick={() => go('Reports')}>View whole report <ArrowUpRight size={14} /></button>
          </div>
        </div>

        <div className="panel stock-panel">
          <div className="panel-head">
            <div><div className="panel-kicker">INVENTORY</div><h3>Fuel stock levels</h3><p>Current tank capacity overview.</p></div>
            <button className="dots" onClick={() => go('Inventory')}><MoreHorizontal /></button>
          </div>
          <div className="stock-total">
            <div><small>TOTAL AVAILABLE</small><b>8,920 <span>L</span></b></div>
            <div className="stock-ring"><div><b>72%</b><small>capacity</small></div></div>
          </div>
          <div className="fuel-list">
            {fuels.map(f => (
              <div className="fuel-row" key={f.name}>
                <div className="fuel-meta"><span>{f.name}</span><b>{f.pct}%</b></div>
                <div className="progress"><i className={f.color} style={{ width: f.pct + '%' }} /></div>
              </div>
            ))}
          </div>
          <button className="text-link" onClick={() => go('Inventory')}>View inventory details <ArrowUpRight size={14} /></button>
        </div>

        <div className="panel actions-panel">
          <div className="panel-head"><div><div className="panel-kicker">GET THINGS DONE</div><h3>Quick actions</h3><p>Shortcuts for your daily tasks.</p></div></div>
          <div className="quick-grid">
            <button onClick={() => setModal('sale')}><span className="quick-icon blue"><ShoppingCart /></span><b>Record sale</b><small>New transaction</small></button>
            <button onClick={() => setModal('stock')}><span className="quick-icon green"><Package /></span><b>Update stock</b><small>Manage inventory</small></button>
            <button onClick={() => go('Reports')}><span className="quick-icon purple"><BarChart3 /></span><b>Full report</b><small>By date folder</small></button>
            <button onClick={() => setModal('customer')}><span className="quick-icon orange"><Users /></span><b>Add customer</b><small>Grow your network</small></button>
          </div>
          <div className="action-tip"><Zap size={15} /><span><b>Tip</b> Run <code>run_pipeline_2x.py</code> with <code>--month</code> and <code>--day</code>, then click Sync.</span><ArrowUpRight size={14} /></div>
        </div>
      </section>

      <section className="bottom-grid">
        <div className="panel transactions-panel">
          <div className="panel-head">
            <div><div className="panel-kicker">LATEST ACTIVITY</div><h3>Recent transactions</h3></div>
            <button className="text-link" onClick={() => go('Fuel Sales')}>View all <ArrowUpRight size={14} /></button>
          </div>
          <div className="table-wrap">
            <table>
              <thead><tr><th>TIME</th><th>FUEL TYPE</th><th>QUANTITY</th><th>AMOUNT</th><th>PAYMENT</th></tr></thead>
              <tbody>
                {filtered.map((t: any, i: number) => (
                  <tr key={i}>
                    <td>{t.time}</td>
                    <td><span className={`fuel-pill ${t.color}`}>{t.fuel}</span></td>
                    <td>{t.qty}</td>
                    <td className="amount">{t.amount}</td>
                    <td><span className="payment-dot">{t.method}</span></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="table-summary">
            <span>Showing {filtered.length} recent transactions</span>
            <button onClick={() => go('Fuel Sales')}>Open sales history <ChevronRight size={13} /></button>
          </div>
        </div>

        <div className="panel alerts-panel">
          <div className="panel-head"><div><div className="panel-kicker">NEEDS YOUR ATTENTION</div><h3>Alerts & notifications</h3></div><span className="alert-count">3</span></div>
          <div className="alert-list">
            <div className="alert-item"><div className="alert-icon red"><CircleAlert /></div><div><b>Premium stock is low</b><p>Tank level is below 10%. Refill recommended.</p><small>8 minutes ago</small></div><span className="alert-mark red-mark" /></div>
            <div className="alert-item"><div className="alert-icon blue"><Users /></div><div><b>Customers counted ({selectedDayLabel})</b><p>{customerCount} distinct vehicle entries logged.</p><small>Just now</small></div><span className="alert-mark blue-mark" /></div>
            <div className="alert-item"><div className="alert-icon green"><CheckCircle2 /></div><div><b>Date report ready</b><p>Report for {selectedDayLabel} is loaded.</p><small>2 hours ago</small></div><span className="alert-mark green-mark" /></div>
          </div>
          <button className="text-link" onClick={() => go('Reports')}>Open whole report <ArrowUpRight size={14} /></button>
        </div>

        <div className="promo-card">
          <div className="promo-bg" />
          <div className="promo-content">
            <span className="promo-label"><Crown size={12} /> FUELPRO INTELLIGENCE</span>
            <h3>Maximize your<br /><em>profits.</em></h3>
            <p>Make smarter decisions with powerful station insights and automation.</p>
            <button onClick={() => setModal('upgrade')}>Discover FuelPro Pro <ArrowUpRight size={14} /></button>
          </div>
          <div className="promo-nozzle"><Droplets size={65} /></div>
          <div className="promo-glow" />
        </div>
      </section>
    </>
  )
}

function ReportsView({
  daysList, selectedDayKey, selectedDayLabel, dayReport,
  records, modelCounts, onSelectDay, onRefresh, flash, go
}: {
  daysList: DayEntry[], selectedDayKey: string, selectedDayLabel: string,
  dayReport: any, records: any[], modelCounts: Record<string, number>,
  onSelectDay: (dayKey: string) => void, onRefresh: () => void,
  flash: (s: string) => void, go: (p: Page) => void
}) {
  const [reportPrompt, setReportPrompt] = useState(DEFAULT_REPORT_PROMPT)
  const [focusAngle, setFocusAngle] = useState('Forecourt customer flow & plate readability')
  const [showPromptBox, setShowPromptBox] = useState(false)
  const [showRawJson, setShowRawJson] = useState(false)

  const totalCustomers = Number(dayReport?.total_customers ?? records.length)
  const platesRead = Number(dayReport?.plates_read_count ?? records.filter(r => r.car_number).length)
  const sourceName = dayReport?.video_source || '—'
  const generatedAt = dayReport?.generated_at_utc || 'Local snapshot'
  const reportFile = dayReport?.report_url || (selectedDayKey ? `/reports/report_${selectedDayKey.replace('/', '_')}.json` : '/reports/dashboard_summary.json')

  const structured = useMemo(
    () =>
      buildStructuredReportSections({
        selectedDayLabel,
        dayReport,
        records,
        modelCounts,
        totalCustomers,
        platesRead,
        focusAngle
      }),
    [selectedDayLabel, dayReport, records, modelCounts, totalCustomers, platesRead, focusAngle]
  )

  const formattedJson = useMemo(() => {
    if (!dayReport) return '{\n  "status": "No JSON payload loaded yet"\n}'
    return JSON.stringify(dayReport, null, 2)
  }, [dayReport])

  const copyFullReport = async () => {
    const text = [
      `FUELPRO STATION REPORT — ${selectedDayLabel.toUpperCase()}`,
      `Source: ${sourceName} | File: ${reportFile} | Generated: ${generatedAt}`,
      `Customers: ${totalCustomers} | Plates Read: ${platesRead} (${structured.plateRate}%) | Unread: ${structured.unreadCount}`,
      '',
      '1. EXECUTIVE SUMMARY',
      structured.executiveSummary,
      '',
      '2. VEHICLE MODEL & FLEET MIX',
      ...structured.fleetMixBullets.map(b => `• ${b}`),
      '',
      '3. LICENSE PLATE (ANPR) AUDIT',
      ...structured.plateAuditBullets.map(b => `• ${b}`),
      '',
      '4. TRACKING & FRAME OBSERVATIONS',
      ...structured.trackingBullets.map(b => `• ${b}`),
      '',
      '5. OPERATIONAL & ML RECOMMENDATIONS',
      ...structured.recommendations.map(b => `• ${b}`)
    ].join('\n')

    try {
      await navigator.clipboard.writeText(text)
      flash('Formatted report copied to clipboard.')
    } catch {
      flash('Could not copy automatically; use Print / Export PDF.')
    }
  }

  return (
    <>
      <section className="welcome-row">
        <div>
          <div className="eyebrow"><span /> PROFESSIONAL TELEMETRY REPORT · {selectedDayLabel.toUpperCase()} <span className="eyebrow-line" /></div>
          <h1>Station & AI Report — {selectedDayLabel}</h1>
          <p>
            Source: <b>{sourceName}</b> · JSON: <code>{reportFile}</code> · Generated: <b>{generatedAt}</b>
          </p>
        </div>
        <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 10 }}>
          {daysList.length > 0 && (
            <select
              aria-label="Choose report date"
              className="date-chip"
              value={selectedDayKey}
              onChange={e => onSelectDay(e.target.value)}
            >
              {daysList.map(d => (
                <option key={d.day_key} value={d.day_key}>
                  {d.label} ({d.total_customers} customers)
                </option>
              ))}
            </select>
          )}
          <button className="secondary-btn" onClick={() => setShowPromptBox(v => !v)}>
            <Sparkles size={14} /> {showPromptBox ? 'Hide Report Prompt' : 'Report Prompt'}
          </button>
          <button className="secondary-btn" onClick={() => setShowRawJson(v => !v)}>
            <Code2 size={14} /> {showRawJson ? 'Hide Beautified JSON' : 'Beautified JSON'}
          </button>
          <button className="secondary-btn" onClick={copyFullReport}>
            <Copy size={14} /> Copy Report
          </button>
          <button className="primary-btn" onClick={() => window.print()}>
            <Printer size={14} /> Print / PDF
          </button>
          <button className="secondary-btn" onClick={() => onRefresh()}>
            <RefreshCw size={14} /> Refresh
          </button>
          <button className="secondary-btn" onClick={() => go('Dashboard')}>
            Dashboard
          </button>
        </div>
      </section>

      {showPromptBox && (
        <section className="panel" style={{ marginBottom: 18 }}>
          <div className="panel-head">
            <div>
              <div className="panel-kicker">REPORT ORGANIZATION PROMPT</div>
              <h3>Customize Report Structure & Focus</h3>
              <p>Adjust the focus lens or prompt instructions used to organize the report sections.</p>
            </div>
            <button
              className="secondary-btn"
              onClick={() => {
                setReportPrompt(DEFAULT_REPORT_PROMPT)
                setFocusAngle('Forecourt customer flow & plate readability')
                flash('Reset report prompt to default.')
              }}
            >
              Reset Prompt
            </button>
          </div>
          <div className="form-grid" style={{ marginBottom: 12 }}>
            <label>
              Report Focus / Angle
              <input
                value={focusAngle}
                onChange={e => setFocusAngle(e.target.value)}
                placeholder="e.g., Peak hour bay load, OCR accuracy, repeat customers"
              />
            </label>
          </div>
          <label style={{ display: 'block', fontSize: 12, opacity: 0.85, marginBottom: 6 }}>
            Organization Prompt Template
          </label>
          <textarea
            rows={7}
            value={reportPrompt}
            onChange={e => setReportPrompt(e.target.value)}
            style={{
              width: '100%',
              borderRadius: 10,
              padding: 12,
              background: 'rgba(10, 19, 32, 0.75)',
              color: '#eaf2ff',
              border: '1px solid #293d58',
              fontSize: 12.5,
              lineHeight: 1.5
            }}
          />
        </section>
      )}

      <section className="stat-grid">
        <div className="stat-card">
          <div className="stat-label">Distinct Customers</div>
          <div className="stat-value">{totalCustomers}<small>VISITS</small></div>
          <div className="stat-bottom"><span>Date: {selectedDayLabel}</span></div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Plates Read</div>
          <div className="stat-value">{platesRead}<small>{structured.plateRate}%</small></div>
          <div className="stat-bottom"><span>Unread: {structured.unreadCount}</span></div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Tracked Frames</div>
          <div className="stat-value">{structured.totalFrames}<small>FRAMES</small></div>
          <div className="stat-bottom"><span>Avg {structured.avgFrames} / vehicle</span></div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Archived Dates</div>
          <div className="stat-value">{daysList.length || 1}<small>REPORTS</small></div>
          <div className="stat-bottom"><span>Source: {sourceName}</span></div>
        </div>
      </section>

      <section className="panel" style={{ marginBottom: 18 }}>
        <div className="panel-head">
          <div>
            <div className="panel-kicker">1. EXECUTIVE SUMMARY</div>
            <h3>Daily Operational & Vision Overview — {selectedDayLabel}</h3>
          </div>
          <span className="date-chip"><FileText size={14} /> {selectedDayLabel}</span>
        </div>
        <p style={{ lineHeight: 1.65, fontSize: 14, marginBottom: 14 }}>{structured.executiveSummary}</p>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: 14 }}>
          <div className="panel" style={{ padding: 14 }}>
            <div className="panel-kicker">2. VEHICLE MODEL & FLEET MIX</div>
            <h4 style={{ marginBottom: 8 }}>Detected Car Models</h4>
            <ul style={{ paddingLeft: 18, margin: 0, lineHeight: 1.6, fontSize: 13 }}>
              {structured.fleetMixBullets.map((b, i) => <li key={i}>{b}</li>)}
            </ul>
          </div>

          <div className="panel" style={{ padding: 14 }}>
            <div className="panel-kicker">3. ANPR & PLATE AUDIT</div>
            <h4 style={{ marginBottom: 8 }}>Number Plate Readability</h4>
            <ul style={{ paddingLeft: 18, margin: 0, lineHeight: 1.6, fontSize: 13 }}>
              {structured.plateAuditBullets.map((b, i) => <li key={i}>{b}</li>)}
            </ul>
          </div>

          <div className="panel" style={{ padding: 14 }}>
            <div className="panel-kicker">4. TRACKING & 5. RECOMMENDATIONS</div>
            <h4 style={{ marginBottom: 8 }}>Pipeline & Station Actions</h4>
            <ul style={{ paddingLeft: 18, margin: 0, lineHeight: 1.6, fontSize: 13 }}>
              {structured.trackingBullets.map((b, i) => <li key={`t-${i}`}>{b}</li>)}
              {structured.recommendations.map((b, i) => <li key={`r-${i}`}>{b}</li>)}
            </ul>
          </div>
        </div>
      </section>

      {showRawJson && (
        <section className="panel" style={{ marginBottom: 18 }}>
          <div className="panel-head">
            <div>
              <div className="panel-kicker">BEAUTIFIED JSON PAYLOAD</div>
              <h3>Formatted Report Data ({reportFile})</h3>
              <p>Pretty-printed JSON structure for {selectedDayLabel}</p>
            </div>
          </div>
          <pre
            style={{
              margin: 0,
              padding: 14,
              borderRadius: 10,
              background: '#08101c',
              border: '1px solid #23334a',
              color: '#cfe3ff',
              fontSize: 12,
              lineHeight: 1.5,
              maxHeight: 420,
              overflow: 'auto'
            }}
          >
            {formattedJson}
          </pre>
        </section>
      )}

      {daysList.length > 0 && (
        <section className="panel" style={{ marginBottom: 18 }}>
          <div className="panel-head">
            <div>
              <h3>Archived Date Reports</h3>
              <p>Click any date row to switch the full report above.</p>
            </div>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>DATE</th>
                  <th>SOURCES</th>
                  <th>CUSTOMERS</th>
                  <th>PLATES READ</th>
                  <th>REPORT FILE</th>
                </tr>
              </thead>
              <tbody>
                {daysList.map(d => (
                  <tr
                    key={d.day_key}
                    onClick={() => onSelectDay(d.day_key)}
                    style={{ cursor: 'pointer', background: d.day_key === selectedDayKey ? 'rgba(52, 211, 153, 0.08)' : undefined }}
                  >
                    <td><b>{d.label}</b></td>
                    <td>{d.clip_count ?? 1}</td>
                    <td>{d.total_customers}</td>
                    <td>{d.plates_read_count}</td>
                    <td>{d.report_url || `/reports/report_${d.month}_${d.day}.json`}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      <section className="panel">
        <div className="panel-head">
          <div>
            <h3>Customer & Vehicle Ledger — {selectedDayLabel}</h3>
            <p>Detailed tracked records ({records.length} entries)</p>
          </div>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>CUSTOMER</th>
                <th>CAR MODEL</th>
                <th>PLATE NUMBER</th>
                <th>CONFIDENCE</th>
                <th>FRAMES</th>
                <th>LAST SEEN</th>
              </tr>
            </thead>
            <tbody>
              {records.length === 0 ? (
                <tr><td colSpan={6}>No customer rows recorded for {selectedDayLabel}.</td></tr>
              ) : (
                records.map((r: any, idx: number) => (
                  <tr key={r.id ?? idx}>
                    <td>{r.customer_name}</td>
                    <td>{r.car_model}</td>
                    <td>{r.car_number || 'Unread'}</td>
                    <td>{r.confidence}</td>
                    <td>{r.visits}</td>
                    <td>{r.last_seen}</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </section>
    </>
  )
}

function AiModulePage({
  page, search, flash, go, records, cameras, setCameras,
  customerCount, platesReadCount, modelCounts, daysList, selectedDayKey,
  selectedDayLabel, onSelectDay, onRefresh, trainingJob, setTrainingJob
}: {
  page: Page, search: string, flash: (s: string) => void, go: (p: Page) => void,
  records: any[], cameras: any[], setCameras: (c: any[]) => void,
  customerCount: number, platesReadCount: number, modelCounts: Record<string, number>,
  daysList: DayEntry[], selectedDayKey: string, selectedDayLabel: string,
  onSelectDay: (dayKey: string) => void, onRefresh: () => void,
  trainingJob: any, setTrainingJob: (j: any) => void
}) {
  const [newCamName, setNewCamName] = useState('')
  const [newCamRtsp, setNewCamRtsp] = useState('')
  const [onlyPlates, setOnlyPlates] = useState(false)
  const [modelFilter, setModelFilter] = useState('ALL')
  const q = search.toLowerCase()

  const startTraining = async () => {
    setTrainingJob({ ...trainingJob, status: 'Running', progress: 15 })
    flash(`Started ${trainingJob.model} training...`)
    try {
      await fetch(`${API_BASE}/api/training/start`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model: trainingJob.model, epochs: trainingJob.epochs })
      })
    } catch {
      // Fallback if backend endpoint is offline
    }
    window.setTimeout(() => {
      setTrainingJob((prev: any) => ({ ...prev, status: 'Completed', progress: 100 }))
      flash('Training run finished.')
    }, 1200)
  }

  const addCamera = () => {
    if (!newCamName.trim()) return
    setCameras([
      ...cameras,
      {
        id: `CAM-0${cameras.length + 1}`,
        name: newCamName.trim(),
        rtsp: newCamRtsp.trim() || 'rtsp://192.168.1.110:554/stream1',
        fps: 24,
        status: 'Online'
      }
    ])
    setNewCamName('')
    setNewCamRtsp('')
    flash('Camera added.')
  }

  const modelOptions = ['ALL', ...Object.keys(modelCounts)]
  const filteredUnified = records.filter(d => {
    if (onlyPlates && !d.car_number) return false
    if (modelFilter !== 'ALL' && d.car_model !== modelFilter) return false
    return `${d.customer_name} ${d.car_model} ${d.plate} ${d.pump}`.toLowerCase().includes(q)
  })

  return (
    <>
      <section className="welcome-row">
        <div>
          <div className="eyebrow"><span /> UNIFIED TELEMETRY · {selectedDayLabel.toUpperCase()} <span className="eyebrow-line" /></div>
          <h1>{page}</h1>
          <p>Date: <b>{selectedDayLabel}</b> · Customers: <b>{customerCount}</b> · Plates Read: <b>{platesReadCount}</b></p>
        </div>
        <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 10 }}>
          {daysList.length > 0 && (
            <select
              aria-label="Select date for analytics"
              className="date-chip"
              value={selectedDayKey}
              onChange={e => {
                setModelFilter('ALL')
                onSelectDay(e.target.value)
              }}
            >
              {daysList.map(d => (
                <option key={d.day_key} value={d.day_key}>
                  {d.label} ({d.total_customers})
                </option>
              ))}
            </select>
          )}
          <button className="secondary-btn" onClick={() => { onRefresh(); flash('Refreshed date telemetry') }}>
            <RefreshCw size={14} /> Refresh
          </button>
          <button className="secondary-btn" onClick={() => go('Dashboard')}>
            Back to Dashboard
          </button>
        </div>
      </section>

      {page === 'Camera Management' ? (
        <section className="panel">
          <div className="panel-head">
            <div><h3>Configured Cameras & Streams</h3><p>Manage live streams and date-indexed clip sources.</p></div>
          </div>
          <div className="form-grid" style={{ marginBottom: 16 }}>
            <input placeholder="Camera / source name" value={newCamName} onChange={e => setNewCamName(e.target.value)} />
            <input placeholder="rtsp://... or clip path" value={newCamRtsp} onChange={e => setNewCamRtsp(e.target.value)} />
            <button className="primary-btn" onClick={addCamera}>Add source</button>
          </div>
          <div className="table-wrap">
            <table>
              <thead><tr><th>ID</th><th>NAME</th><th>SOURCE</th><th>FPS</th><th>STATUS</th></tr></thead>
              <tbody>
                {cameras.map((c: any) => (
                  <tr key={c.id}>
                    <td>{c.id}</td>
                    <td>{c.name}</td>
                    <td>{c.rtsp}</td>
                    <td>{c.fps}</td>
                    <td>{c.status}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      ) : page === 'Model Training' ? (
        <section className="panel">
          <div className="panel-head">
            <div><h3>Model Training Status</h3><p>Status: <b>{trainingJob.status}</b> ({trainingJob.progress}%)</p></div>
            <button className="primary-btn" onClick={startTraining}>Run training job</button>
          </div>
        </section>
      ) : (
        <section className="panel">
          <div className="panel-head">
            <div>
              <h3>Vehicle & Plate Analytics ({selectedDayLabel})</h3>
              <p>Single unified table for tracked vehicles, car models, and number plates ({filteredUnified.length} shown)</p>
            </div>
            <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 10 }}>
              <select
                aria-label="Filter by plate status"
                className="period-select"
                value={onlyPlates ? 'plates-only' : 'all'}
                onChange={e => setOnlyPlates(e.target.value === 'plates-only')}
              >
                <option value="all">All Tracked Vehicles</option>
                <option value="plates-only">Plates Read Only</option>
              </select>
              {modelOptions.length > 1 && (
                <select
                  aria-label="Filter analytics by car model"
                  className="period-select"
                  value={modelFilter}
                  onChange={e => setModelFilter(e.target.value)}
                >
                  {modelOptions.map(m => (
                    <option key={m} value={m}>
                      {m === 'ALL' ? 'All Car Models' : `${m} (${modelCounts[m] ?? 0})`}
                    </option>
                  ))}
                </select>
              )}
            </div>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>CUSTOMER</th>
                  <th>CAR MODEL</th>
                  <th>PLATE NUMBER</th>
                  <th>CONFIDENCE</th>
                  <th>FRAMES</th>
                  <th>LAST SEEN</th>
                </tr>
              </thead>
              <tbody>
                {filteredUnified.length === 0 ? (
                  <tr>
                    <td colSpan={6}>No matching vehicle or plate entries for {selectedDayLabel}.</td>
                  </tr>
                ) : (
                  filteredUnified.map((d: any, i: number) => (
                    <tr key={d.id ?? i}>
                      <td>{d.customer_name}</td>
                      <td>{d.car_model}</td>
                      <td>{d.plate || 'Unread'}</td>
                      <td>{d.confidence}</td>
                      <td>{d.visits}</td>
                      <td>{d.last_seen}</td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </>
  )
}

export default App
