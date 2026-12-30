import { useCallback, useEffect, useRef, useState } from 'react'
import type { CSSProperties } from 'react'
import * as THREE from 'three'
import {
  Activity,
  AlertTriangle,
  ArrowUpRight,
  Bell,
  Camera,
  Check,
  ChevronRight,
  Circle,
  Clock3,
  Eye,
  Gauge,
  History,
  LayoutDashboard,
  LockKeyhole,
  Move3d,
  Play,
  RotateCcw,
  Settings2,
  ShieldCheck,
  Smartphone,
  Volume2,
  Wifi,
  WifiOff,
  Waves,
} from 'lucide-react'
import './App.css'

const API_URL = import.meta.env.VITE_API_URL ?? 'http://127.0.0.1:8765'

type MonitorState = 'NORMAL' | 'CAUTION' | 'WARNING' | 'CRITICAL'

type MonitorResult = {
  state: MonitorState
  score: number
  reasons: string[]
  ear: number
  mar: number
  perclos: number
  head_down: number | null
  head_tilt: number | null
  yaw: number | null
  face_found: boolean
  calibrated: boolean
  phone_warning: boolean
  calibration_remaining: number | null
}

type EventRow = {
  timestamp: string
  state: string
  score: string
  reason: string
}

type NavPage = 'overview' | 'history' | 'settings'

const EMPTY_RESULT: MonitorResult = {
  state: 'NORMAL',
  score: 0,
  reasons: [],
  ear: 0,
  mar: 0,
  perclos: 0,
  head_down: null,
  head_tilt: null,
  yaw: null,
  face_found: false,
  calibrated: false,
  phone_warning: false,
  calibration_remaining: null,
}

function stateLabel(state: MonitorState) {
  return state.charAt(0) + state.slice(1).toLowerCase()
}

function stateClass(state: MonitorState) {
  return `state-${state.toLowerCase()}`
}

function playTone(context: AudioContext, critical: boolean) {
  const start = context.currentTime
  const oscillator = context.createOscillator()
  const gain = context.createGain()
  const frequencies = critical ? [1320, 990, 1320] : [880, 1100]
  oscillator.type = 'sine'
  oscillator.connect(gain)
  gain.connect(context.destination)
  gain.gain.setValueAtTime(0.0001, start)

  frequencies.forEach((frequency, index) => {
    const toneStart = start + index * 0.32
    oscillator.frequency.setValueAtTime(frequency, toneStart)
    gain.gain.setValueAtTime(0.0001, toneStart)
    gain.gain.exponentialRampToValueAtTime(0.32, toneStart + 0.018)
    gain.gain.setValueAtTime(0.32, toneStart + 0.2)
    gain.gain.exponentialRampToValueAtTime(0.0001, toneStart + 0.24)
  })

  oscillator.start(start)
  oscillator.stop(start + frequencies.length * 0.32)
}

function DriverScene({
  result,
}: {
  result: MonitorResult
}) {
  const hostRef = useRef<HTMLDivElement>(null)
  const poseRef = useRef(result)

  useEffect(() => {
    poseRef.current = result
  }, [result])

  useEffect(() => {
    const host = hostRef.current
    if (!host) return

    const scene = new THREE.Scene()
    const camera = new THREE.PerspectiveCamera(36, 1, 0.1, 30)
    camera.position.set(0, 0.15, 5.3)
    const renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true })
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    renderer.setClearColor(0x000000, 0)
    renderer.outputColorSpace = THREE.SRGBColorSpace
    host.appendChild(renderer.domElement)

    scene.add(new THREE.HemisphereLight(0xcce8ff, 0x121c2c, 2.2))
    const keyLight = new THREE.DirectionalLight(0x93d9ff, 3.2)
    keyLight.position.set(-3, 4, 5)
    scene.add(keyLight)
    const rimLight = new THREE.PointLight(0x54f0ca, 2.3, 8)
    rimLight.position.set(2, 1, -1)
    scene.add(rimLight)

    const material = (
      color: number,
      roughness = 0.6,
      metalness = 0.05,
    ) =>
      new THREE.MeshStandardMaterial({ color, roughness, metalness })
    const cabin = new THREE.Group()
    scene.add(cabin)

    const seat = new THREE.Mesh(
      new THREE.BoxGeometry(1.7, 2.35, 0.42),
      material(0x172b3b, 0.84),
    )
    seat.position.set(0.02, -0.5, -0.52)
    cabin.add(seat)

    const torso = new THREE.Mesh(
      new THREE.CapsuleGeometry(0.46, 0.92, 8, 18),
      material(0x253b50, 0.62),
    )
    torso.position.set(0, -0.98, 0.05)
    torso.scale.set(1.23, 1.03, 0.82)
    cabin.add(torso)

    const neck = new THREE.Mesh(
      new THREE.CylinderGeometry(0.16, 0.2, 0.44, 24),
      material(0xb87558, 0.78),
    )
    neck.position.set(0, -0.04, 0.16)
    cabin.add(neck)

    const headPivot = new THREE.Group()
    headPivot.position.set(0, 0.56, 0.18)
    cabin.add(headPivot)
    const face = new THREE.Mesh(
      new THREE.SphereGeometry(0.47, 36, 28),
      material(0xd89a78, 0.72),
    )
    face.scale.set(0.84, 1.05, 0.82)
    headPivot.add(face)

    const hair = new THREE.Mesh(
      new THREE.SphereGeometry(0.455, 36, 24, 0, Math.PI * 2, 0, Math.PI * 0.56),
      material(0x211c1c, 0.9),
    )
    hair.scale.set(0.88, 0.82, 0.92)
    hair.position.set(0, 0.12, -0.01)
    headPivot.add(hair)

    const eyeMaterial = material(0x15202a, 0.3)
    for (const x of [-0.145, 0.145]) {
      const eye = new THREE.Mesh(
        new THREE.SphereGeometry(0.035, 16, 12),
        eyeMaterial,
      )
      eye.position.set(x, 0.045, 0.359)
      headPivot.add(eye)
    }

    const nose = new THREE.Mesh(
      new THREE.SphereGeometry(0.055, 18, 14),
      material(0xc78463, 0.8),
    )
    nose.scale.set(0.62, 1, 0.62)
    nose.position.set(0, -0.04, 0.39)
    headPivot.add(nose)

    const earMaterial = material(0xc88667, 0.76)
    for (const x of [-0.39, 0.39]) {
      const ear = new THREE.Mesh(
        new THREE.SphereGeometry(0.105, 18, 14),
        earMaterial,
      )
      ear.scale.set(0.55, 0.9, 0.6)
      ear.position.set(x, -0.02, 0.07)
      headPivot.add(ear)
    }

    const shoulderLight = new THREE.Mesh(
      new THREE.TorusGeometry(0.69, 0.018, 8, 64),
      new THREE.MeshBasicMaterial({
        color: 0x35d5b0,
        transparent: true,
        opacity: 0.55,
      }),
    )
    shoulderLight.position.set(0, -0.25, 0.25)
    cabin.add(shoulderLight)

    const wheel = new THREE.Mesh(
      new THREE.TorusGeometry(0.64, 0.055, 14, 52),
      material(0x344354, 0.38, 0.5),
    )
    wheel.position.set(-1.16, -0.75, 0.48)
    wheel.rotation.z = -0.16
    cabin.add(wheel)
    const hub = new THREE.Mesh(
      new THREE.CylinderGeometry(0.11, 0.11, 0.09, 24),
      material(0x657989, 0.3, 0.6),
    )
    hub.rotation.x = Math.PI / 2
    hub.position.set(-1.16, -0.75, 0.47)
    cabin.add(hub)

    const cabinFrame = new THREE.Mesh(
      new THREE.TorusGeometry(1.82, 0.025, 8, 72, Math.PI),
      new THREE.MeshStandardMaterial({
        color: 0x345368,
        metalness: 0.52,
        roughness: 0.36,
      }),
    )
    cabinFrame.position.set(0, 0.2, -0.25)
    cabin.add(cabinFrame)

    const floorGlow = new THREE.Mesh(
      new THREE.CircleGeometry(1.72, 64),
      new THREE.MeshBasicMaterial({
        color: 0x153648,
        transparent: true,
        opacity: 0.46,
      }),
    )
    floorGlow.rotation.x = -Math.PI / 2
    floorGlow.scale.set(1.15, 0.52, 1)
    floorGlow.position.set(0, -1.86, -0.15)
    cabin.add(floorGlow)

    const resize = () => {
      const width = Math.max(1, host.clientWidth)
      const height = Math.max(1, host.clientHeight)
      camera.aspect = width / height
      camera.updateProjectionMatrix()
      renderer.setSize(width, height)
    }
    const observer = new ResizeObserver(resize)
    observer.observe(host)
    resize()

    let frameId = 0
    const animate = () => {
      frameId = window.requestAnimationFrame(animate)
      const pose = poseRef.current
      const targetX = THREE.MathUtils.clamp(
        (pose.head_tilt ?? 0) * 3.2,
        -0.38,
        0.38,
      )
      const targetY = THREE.MathUtils.clamp(
        ((pose.yaw ?? 0.5) - 0.5) * 2.6,
        -0.48,
        0.48,
      )
      headPivot.rotation.x += (targetX - headPivot.rotation.x) * 0.07
      headPivot.rotation.y += (targetY - headPivot.rotation.y) * 0.07
      cabin.rotation.y = Math.sin(performance.now() * 0.00028) * 0.025
      renderer.render(scene, camera)
    }
    animate()

    return () => {
      window.cancelAnimationFrame(frameId)
      observer.disconnect()
      renderer.dispose()
      host.removeChild(renderer.domElement)
      scene.traverse((object) => {
        if (object instanceof THREE.Mesh) {
          object.geometry.dispose()
          const materials = Array.isArray(object.material)
            ? object.material
            : [object.material]
          materials.forEach((meshMaterial) => meshMaterial.dispose())
        }
      })
    }
  }, [])

  return <div className="driver-scene" ref={hostRef} aria-label="3D driver view" />
}

function App() {
  const [page, setPage] = useState<NavPage>('overview')
  const [metrics, setMetrics] = useState(EMPTY_RESULT)
  const [events, setEvents] = useState<EventRow[]>([])
  const [stream, setStream] = useState<MediaStream | null>(null)
  const [apiOnline, setApiOnline] = useState(false)
  const [alarmEnabled, setAlarmEnabled] = useState(true)
  const [phoneEnabled, setPhoneEnabled] = useState(true)
  const [marThreshold, setMarThreshold] = useState(0.6)
  const [headThreshold, setHeadThreshold] = useState(0.07)
  const [errorMessage, setErrorMessage] = useState('')
  const [audioMessage, setAudioMessage] = useState('Alarm ready')
  const [trend, setTrend] = useState<number[]>([])
  const [sessionTime] = useState(() =>
    new Date().toLocaleString(undefined, {
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    }),
  )
  const videoRef = useRef<HTMLVideoElement>(null)
  const audioContextRef = useRef<AudioContext | null>(null)
  const lastTrendAt = useRef(0)
  const active = stream !== null

  const refreshEvents = useCallback(async () => {
    try {
      const response = await fetch(`${API_URL}/api/events`)
      if (!response.ok) return
      const data = (await response.json()) as { events: EventRow[] }
      setEvents(data.events)
    } catch {
      // Health polling reports the connection state to the user.
    }
  }, [])

  const playAlarm = useCallback((critical: boolean): string => {
    try {
      const context =
        audioContextRef.current ??
        new window.AudioContext({ latencyHint: 'interactive' })
      audioContextRef.current = context
      if (context.state === 'suspended') {
        void context.resume().catch((error: unknown) =>
          console.error('Could not resume browser audio', error),
        )
      }
      playTone(context, critical)
      return 'Alarm sound sent to your browser audio output'
    } catch (error) {
      const message =
        error instanceof Error ? `Audio unavailable: ${error.message}` : 'Audio unavailable'
      console.error(message, error)
      return message
    }
  }, [])

  const startCamera = useCallback(async () => {
    setErrorMessage('')
    try {
      const health = await fetch(`${API_URL}/api/health`)
      if (!health.ok) throw new Error('Python monitor API is not responding')
      setApiOnline(true)
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error('Camera access is not available in this browser')
      }
      const cameraStream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { width: { ideal: 640 }, height: { ideal: 480 } },
      })
      setStream(cameraStream)
      try {
        const context =
          audioContextRef.current ??
          new window.AudioContext({ latencyHint: 'interactive' })
        audioContextRef.current = context
        await context.resume()
        setAudioMessage('Browser audio is ready')
      } catch {
        setAudioMessage('Browser audio could not be enabled; use Test sound')
      }
    } catch (error) {
      setErrorMessage(
        error instanceof Error
          ? error.message
          : 'Unable to start camera monitoring',
      )
    }
  }, [])

  const stopCamera = useCallback(() => {
    stream?.getTracks().forEach((track) => track.stop())
    setStream(null)
  }, [stream])

  const testAlarm = useCallback(() => {
    if (!alarmEnabled) {
      setAudioMessage('Enable sound warnings to test the alarm')
      return
    }
    setAudioMessage(playAlarm(false))
  }, [alarmEnabled, playAlarm])

  const recalibrate = useCallback(async () => {
    try {
      const response = await fetch(`${API_URL}/api/calibrate`, {
        method: 'POST',
      })
      if (!response.ok) throw new Error('Could not restart calibration')
      setErrorMessage('')
    } catch (error) {
      setErrorMessage(
        error instanceof Error ? error.message : 'Calibration request failed',
      )
    }
  }, [])

  useEffect(() => {
    const video = videoRef.current
    if (video) video.srcObject = stream
    return () => {
      if (video) video.srcObject = null
    }
  }, [stream])

  useEffect(() => {
    let cancelled = false
    let timer = 0
    const check = async () => {
      try {
        const response = await fetch(`${API_URL}/api/health`)
        if (!response.ok) throw new Error('API unavailable')
        const data = (await response.json()) as {
          result: MonitorResult
        }
        if (!cancelled) {
          setApiOnline(true)
          if (!stream) setMetrics(data.result)
        }
      } catch {
        if (!cancelled) setApiOnline(false)
      }
      if (!cancelled) timer = window.setTimeout(check, 4000)
    }
    void check()
    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [stream])

  useEffect(() => {
    if (!apiOnline) return
    const timer = window.setInterval(() => void refreshEvents(), 5000)
    const firstRefresh = window.setTimeout(() => void refreshEvents(), 0)
    return () => {
      window.clearInterval(timer)
      window.clearTimeout(firstRefresh)
    }
  }, [apiOnline, refreshEvents])

  useEffect(() => {
    if (!stream) return
    let cancelled = false
    let timer = 0
    const canvas = document.createElement('canvas')
    const context = canvas.getContext('2d')

    const sendFrame = async () => {
      const video = videoRef.current
      if (!video || !context || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
        if (!cancelled) timer = window.setTimeout(sendFrame, 200)
        return
      }
      canvas.width = video.videoWidth
      canvas.height = video.videoHeight
      context.drawImage(video, 0, 0, canvas.width, canvas.height)
      const frame = await new Promise<Blob | null>((resolve) =>
        canvas.toBlob(resolve, 'image/jpeg', 0.68),
      )
      if (!frame || cancelled) return

      try {
        const response = await fetch(`${API_URL}/api/frame`, {
          method: 'POST',
          headers: { 'Content-Type': 'image/jpeg' },
          body: frame,
        })
        if (!response.ok) throw new Error('Frame analysis failed')
        const result = (await response.json()) as MonitorResult
        if (!cancelled) {
          setMetrics(result)
          setApiOnline(true)
          const now = Date.now()
          if (now - lastTrendAt.current > 900) {
            lastTrendAt.current = now
            setTrend((previous) => [...previous.slice(-23), result.score])
          }
        }
      } catch (error) {
        if (!cancelled) {
          setApiOnline(false)
          setErrorMessage(
            error instanceof Error ? error.message : 'Monitor API disconnected',
          )
        }
      }
      if (!cancelled) timer = window.setTimeout(sendFrame, 160)
    }
    void sendFrame()
    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [stream])

  useEffect(() => {
    if (!apiOnline) return
    const timer = window.setTimeout(async () => {
      try {
        const response = await fetch(`${API_URL}/api/settings`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            mar_threshold: marThreshold,
            head_threshold: headThreshold,
            phone_detection: phoneEnabled,
          }),
        })
        if (!response.ok) throw new Error('Could not update monitor settings')
      } catch (error) {
        setErrorMessage(
          error instanceof Error ? error.message : 'Settings update failed',
        )
      }
    }, 350)
    return () => window.clearTimeout(timer)
  }, [apiOnline, headThreshold, marThreshold, phoneEnabled])

  useEffect(() => {
    const warning = metrics.state === 'WARNING' || metrics.state === 'CRITICAL'
    if (!active || !alarmEnabled || !warning) return
    void playAlarm(metrics.state === 'CRITICAL')
    const timer = window.setInterval(
      () => void playAlarm(metrics.state === 'CRITICAL'),
      1600,
    )
    return () => window.clearInterval(timer)
  }, [active, alarmEnabled, metrics.state, playAlarm])

  useEffect(() => {
    return () => {
      if (audioContextRef.current) void audioContextRef.current.close()
    }
  }, [])

  const statusText = !apiOnline
    ? 'API disconnected'
    : active
      ? 'Monitoring live'
      : 'System ready'
  const riskStyle = {
    '--risk-angle': `${metrics.score * 3.6}deg`,
  } as CSSProperties
  const chartPoints = trend
    .map((score, index) => {
      const x = trend.length < 2 ? 0 : (index / (trend.length - 1)) * 100
      const y = 44 - (score / 100) * 38
      return `${x},${y}`
    })
    .join(' ')
  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">
            <ShieldCheck size={21} strokeWidth={2.2} />
          </div>
          <div>
            <strong>ROADGUARD</strong>
            <span>DRIVER SAFETY SYSTEM</span>
          </div>
        </div>

        <div className="workspace-label">WORKSPACE</div>
        <nav className="main-nav" aria-label="Main navigation">
          <button
            className={page === 'overview' ? 'nav-item selected' : 'nav-item'}
            onClick={() => setPage('overview')}
          >
            <LayoutDashboard size={17} />
            <span>Live overview</span>
            <ChevronRight className="nav-chevron" size={15} />
          </button>
          <button
            className={page === 'history' ? 'nav-item selected' : 'nav-item'}
            onClick={() => setPage('history')}
          >
            <History size={17} />
            <span>Session history</span>
          </button>
          <button
            className={page === 'settings' ? 'nav-item selected' : 'nav-item'}
            onClick={() => setPage('settings')}
          >
            <Settings2 size={17} />
            <span>Detection settings</span>
          </button>
        </nav>

        <div className="sidebar-spacer" />
        <div className="sidebar-safety">
          <div className="safety-icon"><LockKeyhole size={15} /></div>
          <div>
            <strong>On-device analysis</strong>
            <p>Camera frames stay on this computer.</p>
          </div>
        </div>
        <div className="profile">
          <div className="profile-avatar">DR</div>
          <div className="profile-copy">
            <strong>Driver profile</strong>
            <span>Local session</span>
          </div>
          <Circle size={8} className="profile-online" fill="currentColor" />
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div className="breadcrumbs">
            <span>Monitoring</span>
            <ChevronRight size={14} />
            <strong>
              {page === 'overview'
                ? 'Live overview'
                : page === 'history'
                  ? 'Session history'
                  : 'Detection settings'}
            </strong>
          </div>
          <div className="topbar-right">
            <span className="local-pill"><LockKeyhole size={13} /> LOCAL SESSION</span>
            <span className={`connection ${apiOnline ? 'connected' : ''}`}>
              {apiOnline ? <Wifi size={15} /> : <WifiOff size={15} />}
              {apiOnline ? 'Monitor connected' : 'Monitor offline'}
            </span>
            <div className="topbar-divider" />
            <span className="date-label">{sessionTime}</span>
          </div>
        </header>

        <div className="page-content">
          <section className="page-heading">
            <div>
              <div className="eyebrow"><span className="eyebrow-line" /> DRIVER ATTENTION MONITOR</div>
              <h1>
                {page === 'overview'
                  ? 'Good drive starts with awareness.'
                  : page === 'history'
                    ? 'Session history'
                    : 'Detection settings'}
              </h1>
              <p>
                {page === 'overview'
                  ? 'Real-time signals for a safer journey.'
                  : page === 'history'
                    ? 'A local record of recent state changes and alerts.'
                    : 'Tune the live monitor for your camera setup.'}
              </p>
            </div>
            <div className="heading-actions">
              <span className={`system-status ${apiOnline ? 'online' : ''}`}>
                <span className="status-dot" />
                {statusText}
              </span>
              {active ? (
                <button className="button button-stop" onClick={stopCamera}>
                  <span className="stop-square" /> Stop session
                </button>
              ) : (
                <button
                  className="button button-primary"
                  onClick={() => void startCamera()}
                  disabled={!apiOnline}
                  title={!apiOnline ? 'Start the Python web server first' : ''}
                >
                  <Play size={15} fill="currentColor" /> Start monitoring
                </button>
              )}
            </div>
          </section>

          {!apiOnline && (
            <div className="api-notice">
              <WifiOff size={17} />
              <span>
                Start the Python monitor API first:
                <code>python web_server.py</code>
              </span>
            </div>
          )}
          {errorMessage && (
            <div className="error-notice">
              <AlertTriangle size={16} /> {errorMessage}
            </div>
          )}

          {page === 'overview' && (
            <>
              <div className="monitor-grid">
                <section className="panel camera-panel">
                  <div className="panel-heading">
                    <div className="panel-title-group">
                      <div className="panel-icon"><Camera size={16} /></div>
                      <div>
                        <h2>Driver camera</h2>
                        <span className="panel-subtitle">FRONT-FACING • LOCAL</span>
                      </div>
                    </div>
                    <span className={`live-badge ${active ? 'live' : ''}`}>
                      <span className="status-dot" />
                      {active ? 'LIVE' : 'STANDBY'}
                    </span>
                  </div>

                  <div className={`camera-stage ${active ? 'camera-active' : ''}`}>
                    <video
                      ref={videoRef}
                      autoPlay
                      muted
                      playsInline
                      className={active ? 'camera-video visible' : 'camera-video'}
                    />
                    {active ? (
                      <>
                        <div className="camera-grid" />
                        <div className="face-frame">
                          <span className="corner tl" />
                          <span className="corner tr" />
                          <span className="corner bl" />
                          <span className="corner br" />
                          <span className="face-frame-label">
                            {metrics.face_found
                              ? metrics.calibrated
                                ? 'FACE TRACKED'
                                : 'CALIBRATING'
                              : 'ALIGN YOUR FACE'}
                          </span>
                        </div>
                        <div className="camera-caption">
                          <span><span className="record-dot" /> LOCAL ANALYSIS</span>
                          <span>{metrics.phone_warning ? 'PHONE DETECTED' : 'FRAME STREAM ACTIVE'}</span>
                        </div>
                      </>
                    ) : (
                      <div className="camera-placeholder">
                        <div className="camera-placeholder-icon"><Camera size={24} /></div>
                        <strong>Camera preview is paused</strong>
                        <span>Start a session to enable the live driver view.</span>
                        <button
                          className="button button-primary button-small"
                          onClick={() => void startCamera()}
                          disabled={!apiOnline}
                        >
                          <Play size={13} fill="currentColor" /> Start camera
                        </button>
                      </div>
                    )}
                    <div className="camera-corner camera-corner-top" />
                    <div className="camera-corner camera-corner-bottom" />
                  </div>

                  <div className="camera-footer">
                    <span><span className="footer-dot" /> {metrics.face_found ? 'Face tracking active' : 'Waiting for driver'}</span>
                    <span>640 × 480 <i /> 5 FPS analysis</span>
                  </div>
                </section>

                <section className="panel scene-panel">
                  <div className="panel-heading">
                    <div className="panel-title-group">
                      <div className="panel-icon panel-icon-violet"><Move3d size={16} /></div>
                      <div>
                        <h2>Driver pose</h2>
                        <span className="panel-subtitle">3D ATTENTION MODEL</span>
                      </div>
                    </div>
                    <span className="scene-live"><span className="status-dot" /> LIVE POSE</span>
                  </div>
                  <div className="scene-wrap">
                    <div className="scene-grid" />
                    <div className="scene-ring scene-ring-one" />
                    <div className="scene-ring scene-ring-two" />
                    <DriverScene result={metrics} />
                    <div className="scene-tag">
                      <span className="scene-tag-dot" />
                      {metrics.face_found ? 'POSE ESTIMATED' : 'AWAITING INPUT'}
                    </div>
                    <div className="scene-axis">X <i /> Y <i /> Z</div>
                  </div>
                  <div className="pose-footer">
                    <div><span>HEAD TILT</span><strong>{metrics.head_tilt === null ? '--' : `${(metrics.head_tilt * 100).toFixed(0)}°`}</strong></div>
                    <div><span>GAZE ALIGNMENT</span><strong>{metrics.yaw === null ? '--' : metrics.yaw < 0.38 || metrics.yaw > 0.62 ? 'OFF-ROAD' : 'FORWARD'}</strong></div>
                    <div><span>FACE LOCK</span><strong className={metrics.face_found ? 'value-green' : ''}>{metrics.face_found ? 'ACTIVE' : '—'}</strong></div>
                  </div>
                </section>
              </div>

              <div className="lower-grid">
                <section className="panel risk-panel">
                  <div className="panel-heading compact-heading">
                    <div className="panel-title-group">
                      <div className="panel-icon panel-icon-risk"><Gauge size={16} /></div>
                      <div>
                        <h2>Driver risk score</h2>
                        <span className="panel-subtitle">LIVE COMPOSITE SIGNAL</span>
                      </div>
                    </div>
                    <button className="icon-button" aria-label="Recalibrate" onClick={() => void recalibrate()}>
                      <RotateCcw size={15} />
                    </button>
                  </div>
                  <div className="risk-content">
                    <div className={`risk-gauge ${stateClass(metrics.state)}`} style={riskStyle}>
                      <div className="risk-gauge-inner">
                        <strong>{metrics.score}<small>%</small></strong>
                        <span>RISK</span>
                      </div>
                    </div>
                    <div className="risk-details">
                      <span className={`state-pill ${stateClass(metrics.state)}`}>
                        <span className="state-pill-dot" />
                        {stateLabel(metrics.state)}
                      </span>
                      <strong>{metrics.reasons.length ? metrics.reasons.join(' · ') : 'No elevated risk signals'}</strong>
                      <p>
                        {metrics.phone_warning
                          ? 'Phone use detected. Keep attention on the road.'
                          : 'Score combines eye closure, head pose, yawning and phone detection.'}
                      </p>
                    </div>
                  </div>
                  <div className="risk-scale"><span>LOW</span><i /><i /><i /><i /><span>HIGH</span></div>
                </section>

                <section className="panel metrics-panel">
                  <div className="panel-heading compact-heading">
                    <div className="panel-title-group">
                      <div className="panel-icon panel-icon-blue"><Activity size={16} /></div>
                      <div>
                        <h2>Live biometrics</h2>
                        <span className="panel-subtitle">VISUAL INDICATORS</span>
                      </div>
                    </div>
                    <span className="metrics-period"><span className="status-dot" /> NOW</span>
                  </div>
                  <div className="metrics-list">
                    {MetricRow({ icon: <Eye size={15} />, label: 'Eye openness', value: metrics.ear.toFixed(2), unit: 'EAR', progress: Math.min(100, metrics.ear * 200) })}
                    {MetricRow({ icon: <Activity size={15} />, label: 'Mouth opening', value: metrics.mar.toFixed(2), unit: 'MAR', progress: Math.min(100, metrics.mar * 100) })}
                    {MetricRow({ icon: <Waves size={15} />, label: 'PERCLOS', value: `${Math.round(metrics.perclos * 100)}%`, unit: '30 SEC', progress: metrics.perclos * 100 })}
                  </div>
                </section>

                <section className="panel trend-panel">
                  <div className="panel-heading compact-heading">
                    <div className="panel-title-group">
                      <div className="panel-icon panel-icon-mint"><Activity size={16} /></div>
                      <div>
                        <h2>Risk trend</h2>
                        <span className="panel-subtitle">CURRENT SESSION</span>
                      </div>
                    </div>
                    <span className="trend-live">LIVE</span>
                  </div>
                  <div className="trend-chart">
                    <div className="chart-labels"><span>100</span><span>50</span><span>0</span></div>
                    <svg viewBox="0 0 100 48" preserveAspectRatio="none" role="img" aria-label="Risk score history">
                      <defs>
                        <linearGradient id="trendFill" x1="0" x2="0" y1="0" y2="1">
                          <stop offset="0%" stopColor="#46d8bd" stopOpacity=".24" />
                          <stop offset="100%" stopColor="#46d8bd" stopOpacity="0" />
                        </linearGradient>
                      </defs>
                      <path className="chart-grid-line" d="M0 6H100 M0 25H100 M0 44H100" />
                      {trend.length > 1 && (
                        <>
                          <polygon points={`0,48 ${chartPoints} 100,48`} fill="url(#trendFill)" />
                          <polyline points={chartPoints} className="chart-line" />
                        </>
                      )}
                    </svg>
                  </div>
                  <div className="trend-footer"><span>SESSION SIGNAL</span><strong>{active ? 'COLLECTING' : 'NO ACTIVE SESSION'}</strong></div>
                </section>
              </div>

              <div className="bottom-grid">
                <section className="panel event-panel">
                  <div className="panel-heading compact-heading">
                    <div className="panel-title-group">
                      <div className="panel-icon panel-icon-amber"><Bell size={16} /></div>
                      <div>
                        <h2>Recent alerts</h2>
                        <span className="panel-subtitle">LOCAL EVENT LOG</span>
                      </div>
                    </div>
                    <button className="text-button" onClick={() => setPage('history')}>View all <ArrowUpRight size={14} /></button>
                  </div>
                  {EventList({ events: events.slice(0, 4) })}
                </section>
                <section className="session-card">
                  <div className="session-card-top">
                    <div className="session-card-icon"><Clock3 size={17} /></div>
                    <span>SESSION CONTROL</span>
                  </div>
                  <strong>{active ? 'Monitoring in progress' : 'Ready when you are'}</strong>
                  <p>{active ? 'Your camera stream is being analyzed locally.' : 'Start a session to track driver attention.'}</p>
                  <div className="session-meta">
                    <span><span className="status-dot" /> {active ? 'LIVE SESSION' : 'IDLE'}</span>
                    <span>{metrics.calibrated ? 'CALIBRATED' : 'CALIBRATION NEEDED'}</span>
                  </div>
                  <button className="session-recalibrate" onClick={() => void recalibrate()}><RotateCcw size={13} /> Recalibrate face model</button>
                </section>
              </div>
            </>
          )}

          {page === 'history' && (
            <section className="panel history-page">
              <div className="panel-heading">
                <div className="panel-title-group">
                  <div className="panel-icon panel-icon-amber"><History size={16} /></div>
                  <div><h2>Recent monitor events</h2><span className="panel-subtitle">SAVED LOCALLY IN OUTPUTS/EVENTS.CSV</span></div>
                </div>
                <span className="history-count">{events.length} RECORDS</span>
              </div>
              {EventTable({ events })}
            </section>
          )}

          {page === 'settings' && (
            <section className="settings-page">
              <div className="panel settings-card">
                <div className="panel-heading">
                  <div className="panel-title-group">
                    <div className="panel-icon panel-icon-blue"><Settings2 size={16} /></div>
                    <div><h2>Detection thresholds</h2><span className="panel-subtitle">CHANGES APPLY TO THE ACTIVE MONITOR</span></div>
                  </div>
                </div>
                {SettingSlider({ label: 'Yawn detection threshold', description: 'Higher values require a wider mouth opening.', value: marThreshold, min: 0.3, max: 1.2, step: 0.01, unit: '', onChange: setMarThreshold })}
                {SettingSlider({ label: 'Head-drop threshold', description: 'Sensitivity for detecting prolonged head nodding.', value: headThreshold, min: 0.02, max: 0.15, step: 0.005, unit: '', onChange: setHeadThreshold })}
                {ToggleSetting({ icon: <Smartphone size={17} />, label: 'Phone-use warnings', description: 'Detect visible cell phones and add an alert to the session.', checked: phoneEnabled, onChange: setPhoneEnabled })}
                {ToggleSetting({ icon: <Volume2 size={17} />, label: 'Sound warnings', description: 'Play a browser tone at WARNING and CRITICAL levels.', checked: alarmEnabled, onChange: setAlarmEnabled })}
                <div className="settings-actions">
                  <button className="button button-secondary" onClick={() => void recalibrate()}><RotateCcw size={14} /> Recalibrate</button>
                  <button className="button button-secondary" onClick={testAlarm}><Volume2 size={14} /> Test sound</button>
                </div>
                <p className="audio-message">{audioMessage}</p>
              </div>
              <div className="panel privacy-card">
                <div className="privacy-art"><ShieldCheck size={26} /></div>
                <h2>Built for local privacy</h2>
                <p>Video frames are sent only to the Python service running on this computer. No camera footage is uploaded or saved by this interface.</p>
                <div className="privacy-row"><Check size={14} /> Loopback-only monitor API</div>
                <div className="privacy-row"><Check size={14} /> Event history stays in the project</div>
              </div>
            </section>
          )}

          <footer className="page-footer">
            <span>ROADGUARD <i /> DRIVER MONITORING CONCEPT</span>
            <span>Computer vision is an assistive prototype, not a substitute for safe driving.</span>
          </footer>
        </div>
      </main>

      <div className={`audio-indicator ${alarmEnabled ? 'audio-on' : ''}`}>
        <Volume2 size={13} /> {alarmEnabled ? 'SOUND ON' : 'SOUND OFF'}
      </div>
    </div>
  )

  function MetricRow({
    icon,
    label,
    value,
    unit,
    progress,
  }: {
    icon: React.ReactNode
    label: string
    value: string
    unit: string
    progress: number
  }) {
    return (
      <div className="metric-row">
        <div className="metric-row-top">
          <span className="metric-name">{icon}{label}</span>
          <span className="metric-value">{value}<small>{unit}</small></span>
        </div>
        <div className="metric-track"><span style={{ width: `${Math.max(3, progress)}%` }} /></div>
      </div>
    )
  }

  function EventList({ events: rows }: { events: EventRow[] }) {
    if (!rows.length) {
      return <div className="empty-events"><Circle size={8} /> No alerts recorded yet</div>
    }
    return (
      <div className="event-list">
        {rows.map((event, index) => (
          <div className="event-row" key={`${event.timestamp}-${index}`}>
            <div className={`event-marker ${event.state.toLowerCase()}`}><AlertTriangle size={13} /></div>
            <div className="event-copy">
              <strong>{event.reason || `${event.state.toLowerCase()} state`}</strong>
              <span>{event.timestamp.replace('T', ' ')}</span>
            </div>
            <span className={`event-state ${event.state.toLowerCase()}`}>{event.state}</span>
            <strong className="event-score">{event.score}%</strong>
          </div>
        ))}
      </div>
    )
  }

  function EventTable({ events: rows }: { events: EventRow[] }) {
    if (!rows.length) {
      return <div className="empty-history"><History size={22} /><strong>No events yet</strong><span>Start camera monitoring to populate session history.</span></div>
    }
    return (
      <div className="history-table-wrap">
        <table className="history-table">
          <thead><tr><th>TIME</th><th>STATE</th><th>RISK</th><th>DETECTION REASON</th></tr></thead>
          <tbody>
            {rows.map((event, index) => (
              <tr key={`${event.timestamp}-${index}`}>
                <td>{event.timestamp.replace('T', ' ')}</td>
                <td><span className={`event-state ${event.state.toLowerCase()}`}>{event.state}</span></td>
                <td className="table-risk">{event.score}%</td>
                <td>{event.reason || '—'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    )
  }

  function SettingSlider({
    label,
    description,
    value,
    min,
    max,
    step,
    unit,
    onChange,
  }: {
    label: string
    description: string
    value: number
    min: number
    max: number
    step: number
    unit: string
    onChange: (value: number) => void
  }) {
    return (
      <label className="setting-slider">
        <span className="setting-copy"><strong>{label}</strong><small>{description}</small></span>
        <span className="setting-range"><input type="range" min={min} max={max} step={step} value={value} onChange={(event) => onChange(Number(event.target.value))} /><b>{value.toFixed(2)}{unit}</b></span>
      </label>
    )
  }

  function ToggleSetting({
    icon,
    label,
    description,
    checked,
    onChange,
  }: {
    icon: React.ReactNode
    label: string
    description: string
    checked: boolean
    onChange: (checked: boolean) => void
  }) {
    return (
      <label className="toggle-setting">
        <span className="toggle-icon">{icon}</span>
        <span className="setting-copy"><strong>{label}</strong><small>{description}</small></span>
        <input type="checkbox" checked={checked} onChange={(event) => onChange(event.target.checked)} />
        <span className="toggle-track" />
      </label>
    )
  }
}

export default App
