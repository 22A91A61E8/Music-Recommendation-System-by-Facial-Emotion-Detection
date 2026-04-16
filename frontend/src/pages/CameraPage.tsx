import { useEffect, useRef, useState } from 'react'
import { motion } from 'framer-motion'
import toast from 'react-hot-toast'
import Webcam from 'react-webcam'

import { api } from '../services/api'
import type { EmotionPrediction, Recommendation } from '../types'

export function CameraPage() {
  const webcamRef = useRef<Webcam | null>(null)
  const loopTimeoutRef = useRef<number | null>(null)
  const inFlightRef = useRef(false)
  const detectingRef = useRef(false)
  const lastErrorToastAtRef = useRef(0)

  const [detecting, setDetecting] = useState(false)
  const [processing, setProcessing] = useState(false)
  const [prediction, setPrediction] = useState<EmotionPrediction | null>(null)
  const [recommendations, setRecommendations] = useState<Recommendation[]>([])

  const clearLoop = () => {
    if (loopTimeoutRef.current) {
      window.clearTimeout(loopTimeoutRef.current)
      loopTimeoutRef.current = null
    }
  }

  const scheduleNext = () => {
    if (!detectingRef.current) {
      return
    }
    clearLoop()
    loopTimeoutRef.current = window.setTimeout(() => {
      void captureAndDetect()
    }, 3500)
  }

  const captureAndDetect = async () => {
    if (!detectingRef.current || !webcamRef.current || inFlightRef.current) {
      return
    }

    const screenshot = webcamRef.current.getScreenshot()
    if (!screenshot) {
      scheduleNext()
      return
    }

    inFlightRef.current = true
    setProcessing(true)
    try {
      const blob = await (await fetch(screenshot)).blob()
      if (!blob.size) {
        scheduleNext()
        return
      }
      const formData = new FormData()
      formData.append('image', blob, 'frame.jpg')

      const emotionRes = await api.post<EmotionPrediction>('/emotion/predict', formData)
      setPrediction(emotionRes.data)

      const recommendationRes = await api.post<Recommendation[]>('/recommendations/generate', {
        emotion: emotionRes.data.emotion,
        confidence: emotionRes.data.confidence,
        limit: 6,
      })
      setRecommendations(recommendationRes.data)
    } catch {
      const now = Date.now()
      if (now - lastErrorToastAtRef.current > 6000) {
        toast.error('Detection failed. Ensure face is visible and camera permission is enabled.')
        lastErrorToastAtRef.current = now
      }
    } finally {
      inFlightRef.current = false
      setProcessing(false)
      scheduleNext()
    }
  }

  const toggleDetection = () => {
    if (detecting) {
      detectingRef.current = false
      setDetecting(false)
      clearLoop()
      return
    }

    detectingRef.current = true
    setDetecting(true)
    void captureAndDetect()
  }

  useEffect(() => {
    return () => {
      detectingRef.current = false
      clearLoop()
    }
  }, [])

  const logListening = async (track: Recommendation, completed = false) => {
    try {
      await api.post('/recommendations/listen', {
        track_id: track.track_id,
        track_name: track.track_name,
        artist_name: track.artist_name,
        genre: track.genre,
        duration_sec: 30,
        completed,
      })
    } catch {
      // non-blocking telemetry
    }
  }

  return (
    <div className="space-y-6">
      <motion.div initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} className="card">
        <h2 className="section-title">Live Emotion Detection</h2>
        <p className="section-subtitle mt-1">
          {'Camera pipeline: Face detection, transfer-model emotion prediction, dynamic recommendation ranking.'}
        </p>

        <div className="mt-4 grid gap-4 lg:grid-cols-[1.4fr,1fr]">
          <div className="rounded-2xl border border-cyan-300/25 bg-slate-950/70 p-3">
            <Webcam
              audio={false}
              ref={webcamRef}
              mirrored
              screenshotFormat="image/jpeg"
              className="h-[340px] w-full rounded-xl object-cover"
              videoConstraints={{ facingMode: 'user' }}
            />
            <button
              onClick={toggleDetection}
              className={`mt-3 w-full rounded-xl px-4 py-2 font-semibold transition ${
                detecting
                  ? 'bg-rose-500/80 text-white hover:bg-rose-500'
                  : 'bg-cyan-400 text-slate-950 hover:bg-cyan-300'
              }`}
            >
              {detecting ? 'Stop Live Detection' : 'Start Live Detection'}
            </button>
          </div>

          <div className="rounded-2xl border border-cyan-300/25 bg-slate-950/50 p-4">
            <h3 className="font-heading text-lg text-cyan-100">Latest Prediction</h3>
            {prediction ? (
              <div className="mt-3 space-y-2 text-sm text-slate-200">
                <p>
                  <span className="text-cyan-300">Emotion:</span> {prediction.emotion}
                </p>
                <p>
                  <span className="text-cyan-300">Confidence:</span> {(prediction.confidence * 100).toFixed(2)}%
                </p>
                <p>
                  <span className="text-cyan-300">Detector:</span> {prediction.detector}
                </p>
                <p>
                  <span className="text-cyan-300">Timestamp:</span> {new Date(prediction.timestamp).toLocaleTimeString()}
                </p>
              </div>
            ) : (
              <p className="mt-3 text-sm text-slate-400">No prediction yet. Start detection to stream live inference.</p>
            )}
            {processing ? <p className="mt-4 text-xs text-cyan-300">Processing frame...</p> : null}
          </div>
        </div>
      </motion.div>

      <motion.div initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.1 }} className="card">
        <h3 className="font-heading text-lg text-cyan-100">Realtime Recommendation Feed</h3>
        <div className="mt-4 grid gap-4 md:grid-cols-2 xl:grid-cols-3">
          {recommendations.map((track) => (
            <article key={track.track_id} className="rounded-xl border border-slate-700 bg-slate-950/70 p-3">
              {track.artwork_url ? (
                <img src={track.artwork_url} alt={track.track_name} className="h-40 w-full rounded-lg object-cover" />
              ) : null}
              <h4 className="mt-2 font-heading text-base text-cyan-100">{track.track_name}</h4>
              <p className="text-sm text-slate-300">{track.artist_name}</p>
              <p className="text-xs text-slate-400">{track.genre ?? 'Unknown genre'}</p>
              {track.preview_url ? (
                <audio
                  controls
                  className="mt-2 w-full"
                  onPlay={() => logListening(track, false)}
                  onEnded={() => logListening(track, true)}
                >
                  <source src={track.preview_url} type="audio/mp4" />
                </audio>
              ) : (
                <p className="mt-2 text-xs text-amber-300">Preview not available for this track.</p>
              )}
              <p className="mt-2 text-xs text-cyan-300">Score: {(track.score * 100).toFixed(1)}</p>
            </article>
          ))}
          {recommendations.length === 0 ? (
            <p className="text-sm text-slate-400">No recommendations yet. Detection will auto-generate fresh tracks.</p>
          ) : null}
        </div>
      </motion.div>
    </div>
  )
}
