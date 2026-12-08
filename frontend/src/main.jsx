import React, { useEffect, useMemo, useState } from 'react';
import { createRoot } from 'react-dom/client';
import {
  Activity, LayoutDashboard, ScanSearch, MapPinned, FileText,
  ChartNoAxesCombined, Settings, Search, Bell, UserRound,
  Upload, Image as ImageIcon, MapPin, Database, RefreshCw,
  ShieldAlert, CheckCircle2, LoaderCircle, RotateCcw, Menu,
  X, Navigation, AlertTriangle, ChevronRight, Crosshair
} from 'lucide-react';

import {
  MapContainer, TileLayer, Marker, Popup, useMapEvents
} from 'react-leaflet';

import L from 'leaflet';
import 'leaflet/dist/leaflet.css';
import './style.css';

const API = 'http://127.0.0.1:8000';

const DEFECT_COLORS = {
  pothole: '#DC2626',
  'alligator crack': '#16A34A',
  'longitudinal crack': '#2563EB',
  'transverse crack': '#D97706',
  'block crack': '#9333EA',
  'edge crack': '#DB2777',
  'other corruption': '#64748B',
  default: '#0891B2'
};

function getDefectColor(type) {
  const name = String(type || '').toLowerCase().trim();

  if (DEFECT_COLORS[name]) return DEFECT_COLORS[name];
  if (name.includes('pothole')) return DEFECT_COLORS.pothole;
  if (name.includes('alligator')) return DEFECT_COLORS['alligator crack'];
  if (name.includes('longitudinal')) return DEFECT_COLORS['longitudinal crack'];
  if (name.includes('transverse')) return DEFECT_COLORS['transverse crack'];
  if (name.includes('block crack')) return DEFECT_COLORS['block crack'];
  if (name.includes('edge crack')) return DEFECT_COLORS['edge crack'];
  if (name.includes('other')) return DEFECT_COLORS['other corruption'];

  return DEFECT_COLORS.default;
}

function createDefectIcon(type) {
  const color = getDefectColor(type);

  return L.divIcon({
    className: 'defect-map-marker',
    html: `<div style="width:24px;height:24px;background:${color};border:3px solid white;border-radius:50% 50% 50% 0;transform:rotate(-45deg);box-shadow:0 2px 7px #102a4333"></div>`,
    iconSize: [30, 30],
    iconAnchor: [15, 30],
    popupAnchor: [0, -28]
  });
}

function DefectMap({ reports }) {
  const mappedReports = reports.filter((report) => {
    const lat = Number(report.latitude);
    const lon = Number(report.longitude);

    return report.latitude !== null &&
      report.latitude !== '' &&
      report.longitude !== null &&
      report.longitude !== '' &&
      Number.isFinite(lat) &&
      Number.isFinite(lon) &&
      lat >= -90 && lat <= 90 &&
      lon >= -180 && lon <= 180;
  });

  const first = mappedReports[0];
  const center = first
    ? [Number(first.latitude), Number(first.longitude)]
    : [20.5937, 78.9629];

  const types = [...new Set(
    mappedReports.map((report) => report.defect_type || 'Unknown defect')
  )];

  return (
    <section className="content-card map-section" id="map">
      <div className="section-heading">
        <div>
          <span className="section-kicker">GEOGRAPHIC OVERVIEW</span>
          <h2><MapPinned size={20} /> Road defect map</h2>
          <p>Explore saved reports by their recorded coordinates.</p>
        </div>
        <span className="count-pill">{mappedReports.length} locations</span>
      </div>

      <div className="map-legend">
        {types.map((type) => (
          <span className="legend-item" key={type}>
            <i style={{ background: getDefectColor(type) }} />
            {type}
          </span>
        ))}
      </div>

      <div className="map-frame">
        <MapContainer
          key={`${center[0]}-${center[1]}-${mappedReports.length}`}
          center={center}
          zoom={first ? 12 : 5}
          scrollWheelZoom
          style={{ height: '100%', width: '100%' }}
        >
          <TileLayer
            attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
            url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
          />

          {mappedReports.map((report) => (
            <Marker
              key={report.id}
              position={[Number(report.latitude), Number(report.longitude)]}
              icon={createDefectIcon(report.defect_type)}
            >
              <Popup>
                <div className="map-popup">
                  <strong>{report.defect_type || 'Unknown defect'}</strong>
                  <p><b>Severity:</b> {String(report.severity || 'Unknown').toUpperCase()}</p>
                  <p><b>Status:</b> {report.status || 'Unknown'}</p>
                  <p><b>Latitude:</b> {report.latitude}</p>
                  <p><b>Longitude:</b> {report.longitude}</p>
                  <p><b>Report ID:</b> {report.id}</p>
                </div>
              </Popup>
            </Marker>
          ))}
        </MapContainer>
      </div>

      {mappedReports.length === 0 && (
        <p className="empty-note">
          No reports with valid coordinates are available yet.
        </p>
      )}

      <p className="map-caption">
        Pin colors represent defect types. Severity and report details appear when you select a pin.
      </p>
    </section>
  );
}


// --------------------------------------------------
// LOCATION PICKER MAP
// --------------------------------------------------
function LocationPicker({ latitude, longitude, onSelect }) {
  const lat = Number(latitude);
  const lon = Number(longitude);
  const valid = latitude !== '' && longitude !== '' && Number.isFinite(lat) &&
    Number.isFinite(lon) && lat >= -90 && lat <= 90 && lon >= -180 && lon <= 180;
  const center = valid ? [lat, lon] : [18.6298, 73.7997];

  function MapClickHandler() {
    useMapEvents({
      click(event) {
        onSelect(event.latlng.lat.toFixed(7), event.latlng.lng.toFixed(7));
      }
    });
    return null;
  }

  return (
    <div className="location-picker-map">
      <MapContainer center={center} zoom={valid ? 16 : 12} scrollWheelZoom style={{ height: '100%', width: '100%' }}>
        <TileLayer
          attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
          url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
        />
        <MapClickHandler />
        {valid && <Marker position={[lat, lon]}><Popup>Selected road defect location</Popup></Marker>}
      </MapContainer>
    </div>
  );
}

function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState('');
  const [result, setResult] = useState(null);

  const [busy, setBusy] = useState(false);
  const [saving, setSaving] = useState(false);
  const [locationLoading, setLocationLoading] = useState(false);
  const [error, setError] = useState('');
  const [message, setMessage] = useState('');

  const [latitude, setLatitude] = useState('');
  const [longitude, setLongitude] = useState('');
  const [showLocationMap, setShowLocationMap] = useState(false);
  const [stats, setStats] = useState(null);
  const [reports, setReports] = useState([]);
  const [search, setSearch] = useState('');
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [activeNav, setActiveNav] = useState('dashboard');

  async function loadReports() {
    try {
      const [statsResponse, reportsResponse] = await Promise.all([
        fetch(`${API}/api/reports/stats`),
        fetch(`${API}/api/reports`)
      ]);

      if (!statsResponse.ok || !reportsResponse.ok) {
        throw new Error('Could not load database reports.');
      }

      const statsData = await statsResponse.json();
      const reportsData = await reportsResponse.json();

      setStats(statsData);
      setReports(
        Array.isArray(reportsData)
          ? reportsData
          : reportsData.reports || []
      );
      setError('');
    } catch {
      setError('Could not load reports. Check that the FastAPI backend is running.');
    }
  }

  useEffect(() => {
    loadReports();
  }, []);

  function choose(selectedFile) {
    if (!selectedFile) return;

    if (!selectedFile.type.startsWith('image/')) {
      setError('Please select a valid image file.');
      return;
    }

    if (preview) URL.revokeObjectURL(preview);

    setFile(selectedFile);
    setPreview(URL.createObjectURL(selectedFile));
    setResult(null);
    setError('');
    setMessage('');
  }

  function reset() {
    if (preview) URL.revokeObjectURL(preview);

    setFile(null);
    setPreview('');
    setResult(null);
    setLatitude('');
    setLongitude('');
    setError('');
    setMessage('');
  }

  function getMyLocation() {
    setError('');
    setMessage('');

    if (!navigator.geolocation) {
      setError('GPS location is not supported by this browser.');
      return;
    }

    setLocationLoading(true);

    navigator.geolocation.getCurrentPosition(
      (position) => {
        setLatitude(position.coords.latitude.toFixed(7));
        setLongitude(position.coords.longitude.toFixed(7));
        setLocationLoading(false);
        setMessage('Current device location retrieved. Confirm that it matches the photo location.');
      },
      (err) => {
        const messages = {
          1: 'Location permission denied. Allow location access in your browser settings.',
          2: 'Location is unavailable. Please try again.',
          3: 'Location request timed out. Please try again.'
        };

        setError(messages[err.code] || 'Could not get your location.');
        setLocationLoading(false);
      },
      { enableHighAccuracy: true, timeout: 15000, maximumAge: 0 }
    );
  }

  async function run() {
    if (!file) {
      setError('Choose a road image first.');
      return;
    }

    setBusy(true);
    setError('');
    setMessage('');
    setResult(null);

    try {
      const formData = new FormData();
      formData.append('file', file);

      const response = await fetch(`${API}/api/predict`, {
        method: 'POST',
        body: formData
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || 'Prediction failed.');
      }

      setResult(data);
    } catch (err) {
      setError(`${err.message} Check the backend and model files.`);
    } finally {
      setBusy(false);
    }
  }

  async function saveReports() {
    if (!result || !result.detections?.length) {
      setError('Run detection and ensure at least one defect is found.');
      return;
    }

    if (latitude.trim() === '' || longitude.trim() === '') {
      setError('Get your location or enter the photo location coordinates.');
      return;
    }

    const lat = Number(latitude);
    const lon = Number(longitude);

    if (
      !Number.isFinite(lat) || !Number.isFinite(lon) ||
      lat < -90 || lat > 90 || lon < -180 || lon > 180
    ) {
      setError('Enter valid latitude and longitude values.');
      return;
    }

    setSaving(true);
    setError('');
    setMessage('');

    let saved = 0;

    try {
      for (const defect of result.detections) {
        const response = await fetch(`${API}/api/reports`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            defect_type: defect.defect,
            severity: String(defect.severity).toLowerCase(),
            detection_confidence: defect.detection_confidence,
            severity_confidence: defect.severity_confidence,
            latitude: lat,
            longitude: lon,
            image_path: file?.name || null
          })
        });

        const data = await response.json();

        if (!response.ok) {
          throw new Error(data.detail || 'Failed to save a report.');
        }

        saved += 1;
      }

      setMessage(`${saved} report(s) saved successfully to MySQL.`);
      await loadReports();
    } catch (err) {
      setError(`Saving failed: ${err.message}`);
    } finally {
      setSaving(false);
    }
  }

  const filteredReports = useMemo(() => {
    const term = search.toLowerCase().trim();
    if (!term) return reports;

    return reports.filter((report) =>
      [
        report.id,
        report.defect_type,
        report.severity,
        report.status,
        report.latitude,
        report.longitude
      ].some((value) => String(value ?? '').toLowerCase().includes(term))
    );
  }, [reports, search]);

  const highCount = stats?.high_reports ?? 'â€”';
  const lowCount = stats?.low_reports ?? 'â€”';
  const totalCount = stats?.total_reports ?? reports.length;
  const defectTypeCount = new Set(reports.map((r) => r.defect_type)).size;
  const displayImage = result?.image_base64
    ? `data:image/jpeg;base64,${result.image_base64}`
    : preview;

  function goTo(id) {
    setActiveNav(id);
    setSidebarOpen(false);
    document.getElementById(id)?.scrollIntoView({ behavior: 'smooth' });
  }

  return (
    <div className="app-shell">
      <aside className={`sidebar ${sidebarOpen ? 'sidebar-open' : ''}`}>
        <div className="sidebar-brand">
          <div className="brand-symbol"><Activity size={23} /></div>
          <div>
            <strong>RoadSight AI</strong>
            <span>Road intelligence</span>
          </div>
          <button className="sidebar-close" onClick={() => setSidebarOpen(false)} aria-label="Close navigation">
            <X size={19} />
          </button>
        </div>

        <div className="nav-caption">WORKSPACE</div>
        <nav className="sidebar-nav">
          <button className={activeNav === 'dashboard' ? 'nav-item active' : 'nav-item'} onClick={() => goTo('dashboard')}>
            <LayoutDashboard size={18} /> Dashboard
          </button>
          <button className={activeNav === 'inspection' ? 'nav-item active' : 'nav-item'} onClick={() => goTo('inspection')}>
            <ScanSearch size={18} /> Image inspection
          </button>
          <button className={activeNav === 'map' ? 'nav-item active' : 'nav-item'} onClick={() => goTo('map')}>
            <MapPinned size={18} /> Defect map
          </button>
          <button className={activeNav === 'reports' ? 'nav-item active' : 'nav-item'} onClick={() => goTo('reports')}>
            <FileText size={18} /> Reports
          </button>
          <button className={activeNav === 'analytics' ? 'nav-item active' : 'nav-item'} onClick={() => goTo('analytics')}>
            <ChartNoAxesCombined size={18} /> System workflow
          </button>
        </nav>

        <div className="sidebar-bottom">
          <div className="sidebar-status">
            <span className="online-dot" />
            <div><strong>AI prototype</strong><small>YOLO26n + CNN</small></div>
          </div>
          <div className="sidebar-footer">ROAD INFRASTRUCTURE<br />DEFECT DETECTION</div>
        </div>
      </aside>

      {sidebarOpen && <button className="sidebar-overlay" onClick={() => setSidebarOpen(false)} aria-label="Close menu" />}

      <div className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button className="mobile-menu" onClick={() => setSidebarOpen(true)} aria-label="Open menu">
              <Menu size={21} />
            </button>
            <div>
              <span className="breadcrumb">Workspace <ChevronRight size={13} /> Dashboard</span>
              <h1>Road inspection dashboard</h1>
            </div>
          </div>

          <div className="topbar-actions">
            <label className="global-search">
              <Search size={17} />
              <input
                value={search}
                onChange={(event) => setSearch(event.target.value)}
                placeholder="Search reports..."
                aria-label="Search reports"
              />
              {search && <button type="button" onClick={() => setSearch('')} aria-label="Clear search"><X size={15} /></button>}
            </label>
            <span className="topbar-status"><span className="online-dot" /> Prototype</span>
            <div className="avatar"><UserRound size={18} /></div>
          </div>
        </header>

        <main className="page-content" id="dashboard">
          <section className="welcome-banner">
            <div>
             <span className="banner-eyebrow">
  <Activity size={14} /> ROADSIGHT AI · INTELLIGENT ROAD MONITORING
</span>
<h2>Detect road defects.<br /><span>Build safer roads.</span></h2>
              <p>Detect road damage, estimate severity and review recorded locations in one workspace.</p>
              <button className="banner-button" onClick={() => goTo('inspection')}>
                <ScanSearch size={17} /> Start inspection <ChevronRight size={16} />
              </button>
            </div>
            <div className="banner-illustration"><ShieldAlert size={82} strokeWidth={1.15} /><span>DETECT Â· CLASSIFY Â· REVIEW</span></div>
          </section>

          <section className="stats-grid">
            <div className="stat-card">
              <div className="stat-icon blue"><Database size={19} /></div>
              <div><span>Total reports</span><strong>{totalCount}</strong><small>Stored in database</small></div>
            </div>
            <div className="stat-card">
              <div className="stat-icon red"><AlertTriangle size={19} /></div>
              <div><span>High severity</span><strong>{highCount}</strong><small>Reports classified high</small></div>
            </div>
            <div className="stat-card">
              <div className="stat-icon green"><CheckCircle2 size={19} /></div>
              <div><span>Low severity</span><strong>{lowCount}</strong><small>Reports classified low</small></div>
            </div>
            <div className="stat-card">
              <div className="stat-icon purple"><MapPin size={19} /></div>
              <div><span>Defect types</span><strong>{defectTypeCount}</strong><small>Types in saved reports</small></div>
            </div>
          </section>

          <section className="inspection-grid" id="inspection">
            <div className="content-card">
              <div className="section-heading">
                <div>
                  <span className="section-kicker">STEP 01</span>
                  <h2><ImageIcon size={20} /> Image inspection</h2>
                  <p>Upload a road image to begin analysis.</p>
                </div>
                <span className="soft-tag">JPG Â· PNG Â· WEBP</span>
              </div>

              <label className="upload-zone">
                {preview ? (
                  <img src={preview} alt="Selected road image" />
                ) : (
                  <div className="upload-placeholder">
                    <div className="upload-icon"><Upload size={25} /></div>
                    <strong>Upload a road image</strong>
                    <span>Drag-and-drop is not required â€” click to browse.</span>
                    <small>Choose a JPG, PNG or WEBP image</small>
                  </div>
                )}
                <input type="file" accept="image/*" capture="environment" onChange={(event) => choose(event.target.files?.[0])} />
              </label>

              <div className="button-row">
                <button className="btn-primary" onClick={run} disabled={busy || !file} type="button">
                  {busy ? <LoaderCircle className="spin" size={17} /> : <Activity size={17} />}
                  {busy ? 'Analyzing image...' : 'Detect defects'}
                </button>
                <button className="btn-secondary" onClick={reset} type="button"><RotateCcw size={16} /> Reset</button>
              </div>

              <div className="privacy-note">
                <ShieldAlert size={16} />
                <span>Review the detected regions before using results for reporting.</span>
              </div>
            </div>

            <div className="content-card results-card">
              <div className="section-heading">
                <div>
                  <span className="section-kicker">STEP 02</span>
                  <h2><ScanSearch size={20} /> Detection result</h2>
                  <p>YOLO defect detection + CNN severity estimate.</p>
                </div>
                <span className={`count-pill ${result ? 'success-pill' : ''}`}>
                  {result ? `${result.detections?.length ?? result.count ?? 0} found` : 'Awaiting image'}
                </span>
              </div>

              {result ? (
                <>
                  <div className="result-image">
                    <img src={displayImage} alt="Annotated road defect detection result" />
                  </div>

                  <div className="result-metrics">
                    <div><span>Detections</span><strong>{result.detections?.length ?? result.count ?? 0}</strong></div>
                    <div><span>Severity classes</span><strong>Low / High</strong></div>
                  </div>

                  {result.detections?.length ? (
                    <div className="detection-list">
                      {result.detections.map((defect, index) => (
                        <div className="detection-row" key={`${defect.defect}-${index}`}>
                          <span className="defect-color-dot" style={{ background: getDefectColor(defect.defect) }} />
                          <div className="detection-details">
                            <strong>{defect.defect}</strong>
                            <span>Detection confidence: {(Number(defect.detection_confidence) * 100).toFixed(1)}%</span>
                          </div>
                          <span className={`severity-badge ${String(defect.severity).toLowerCase()}`}>
                            {String(defect.severity).toUpperCase()} Â· {(Number(defect.severity_confidence) * 100).toFixed(1)}%
                          </span>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <div className="no-detections">No defects were detected in this image.</div>
                  )}

                  {result.note && <p className="model-note">{result.note}</p>}

                  {!!result.detections?.length && (
                    <div className="location-box">
                      <div className="location-heading">
                        <div>
                          <span className="section-kicker">STEP 03</span>
                          <h3><MapPin size={19} /> Defect location</h3>
                        </div>
                        <span className="soft-tag">GPS / Manual / Map</span>
                      </div>

                      <p className="location-help">Use the photo's actual location. Your current device location may be different.</p>

                      <button className="btn-secondary location-button" onClick={getMyLocation} disabled={locationLoading} type="button">
                        {locationLoading ? <LoaderCircle className="spin" size={16} /> : <Crosshair size={16} />}
                        {locationLoading ? 'Getting location...' : 'Use my current location'}
                      </button>

                      <button className="btn-secondary location-button map-toggle-button" onClick={() => setShowLocationMap((previous) => !previous)} type="button" aria-expanded={showLocationMap}>
                        <MapPinned size={17} />
                        {showLocationMap ? 'Hide location map' : 'Select location on map'}
                        <ChevronRight size={16} className={showLocationMap ? 'map-toggle-icon open' : 'map-toggle-icon'} />
                      </button>

                      {showLocationMap && (
                        <div className="map-picker-panel">
                          <div className="map-picker-heading">
                            <strong>Choose the road location</strong>
                            <span>Click anywhere on the map to set the marker and coordinates.</span>
                          </div>
                          <LocationPicker
                            latitude={latitude}
                            longitude={longitude}
                            onSelect={(lat, lon) => {
                              setLatitude(lat);
                              setLongitude(lon);
                              setError('');
                              setMessage('Map location selected. Confirm the coordinates before saving.');
                            }}
                          />
                          <p className="map-picker-help"><MapPin size={15} /> Zoom in for a more precise location.</p>
                        </div>
                      )}

                      <div className="coordinate-grid">
                        <label>Latitude
                          <input type="number" step="any" min="-90" max="90" value={latitude} placeholder="e.g. 18.6298" onChange={(event) => setLatitude(event.target.value)} />
                        </label>
                        <label>Longitude
                          <input type="number" step="any" min="-180" max="180" value={longitude} placeholder="e.g. 73.7997" onChange={(event) => setLongitude(event.target.value)} />
                        </label>
                      </div>

                      <button className="btn-primary save-button" onClick={saveReports} disabled={saving} type="button">
                        {saving ? <LoaderCircle className="spin" size={17} /> : <Database size={17} />}
                        {saving ? 'Saving reports...' : 'Confirm location & save reports'}
                      </button>
                    </div>

                  )}
                </>
              ) : (
                <div className="result-empty">
                  <div className="empty-icon"><ScanSearch size={32} /></div>
                  <strong>Your analysis will appear here</strong>
                  <span>Upload an image and select Detect defects.</span>
                  <div className="empty-checks">
                    <span><CheckCircle2 size={15} /> Defect class</span>
                    <span><CheckCircle2 size={15} /> Severity estimate</span>
                    <span><CheckCircle2 size={15} /> Confidence scores</span>
                  </div>
                </div>
              )}
            </div>
          </section>

          {error && <div className="alert-message error-message"><AlertTriangle size={18} />{error}</div>}
          {message && <div className="alert-message success-message"><CheckCircle2 size={18} />{message}</div>}

          <DefectMap reports={reports} />

          <section className="content-card reports-section" id="reports">
            <div className="section-heading">
              <div>
                <span className="section-kicker">DATABASE</span>
                <h2><FileText size={20} /> Recent defect reports</h2>
                <p>Reports retrieved from your MySQL database.</p>
              </div>
              <button className="btn-secondary refresh-button" onClick={loadReports} type="button">
                <RefreshCw size={16} /> Refresh
              </button>
            </div>

            <div className="table-toolbar">
              <span>{filteredReports.length} report(s)</span>
              <span className="table-hint">Search using the top search bar</span>
            </div>

            {filteredReports.length ? (
              <div className="table-scroll">
                <table className="reports-table">
                  <thead>
                    <tr>
                      <th>ID</th><th>Defect type</th><th>Severity</th>
                      <th>Latitude</th><th>Longitude</th><th>Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredReports.map((report) => (
                      <tr key={report.id}>
                        <td className="report-id">#{report.id}</td>
                        <td><span className="table-defect-dot" style={{ background: getDefectColor(report.defect_type) }} />{report.defect_type}</td>
                        <td><span className={`table-severity ${String(report.severity || '').toLowerCase()}`}>{String(report.severity || 'Unknown').toUpperCase()}</span></td>
                        <td>{report.latitude ?? 'â€”'}</td>
                        <td>{report.longitude ?? 'â€”'}</td>
                        <td><span className="status-label">{report.status || 'Unknown'}</span></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="table-empty">{search ? 'No reports match your search.' : 'No reports have been saved yet.'}</div>
            )}
          </section>

          <section className="content-card workflow-section" id="analytics">
            <div className="section-heading">
              <div>
                <span className="section-kicker">PROCESS OVERVIEW</span>
                <h2><ChartNoAxesCombined size={20} /> How the system works</h2>
                <p>From road image to a recorded defect report.</p>
              </div>
            </div>
            <div className="workflow-steps">
              <div><span>01</span><strong>YOLO26n</strong><small>Detect defect regions</small></div>
              <ChevronRight className="workflow-arrow" size={18} />
              <div><span>02</span><strong>Crop region</strong><small>Extract each detection</small></div>
              <ChevronRight className="workflow-arrow" size={18} />
              <div><span>03</span><strong>CNN</strong><small>Estimate Low / High severity</small></div>
              <ChevronRight className="workflow-arrow" size={18} />
              <div><span>04</span><strong>MySQL</strong><small>Store and review reports</small></div>
            </div>
          </section>

          <footer className="app-footer">
            <span><Activity size={14} /> RoadSight AI</span>
            <span>Academic prototype Â· Severity predictions require validation before real-world use.</span>
          </footer>
        </main>
      </div>
    </div>
  );
}

createRoot(document.getElementById('root')).render(<App />);