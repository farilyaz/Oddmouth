'use client';

import { useEffect, useRef, useState, type CSSProperties } from 'react';
import Mouth from './mouth';
import SpeakingMouth from './speaking-mouth';
import animation from '../demo/lip-sync.json';
import AudioOptions from './audio-options';
import { DEFAULT_AUDIO } from './lib/audio-effects';
import { useEditedAudio } from './use-edited-audio';
import type { MouthCue } from './lib/lip-sync';
import { siteModels, type Model } from './lib/models';

const SAMPLE = animation.transcript;
const SAMPLE_URL = '/audio/oddmouth-demo.wav';
type Speech = { url: string; cues: MouthCue[]; duration: number };
const clock = (seconds: number) => `${Math.floor(seconds / 60)}:${Math.floor(seconds % 60).toString().padStart(2, '0')}`;


export default function Home() {
  const audio = useRef<HTMLAudioElement>(null);
  const about = useRef<HTMLDialogElement>(null);
  const [text, setText] = useState(SAMPLE);
  const [editing, setEditing] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [time, setTime] = useState(0);
  const [duration, setDuration] = useState(5);
  const [error, setError] = useState('');
  const [more, setMore] = useState(false);
  const [settings, setSettings] = useState(DEFAULT_AUDIO);
  const [models, setModels] = useState<Model[]>([]);
  const [chosen, setChosen] = useState('');
  const [speech, setSpeech] = useState<Speech | null>(null);
  const [generating, setGenerating] = useState('');
  const editedAudio = useEditedAudio(audio, speech?.url ?? SAMPLE_URL, settings, setError);
  const model = models.find(item => item.key === chosen) ?? models[0];
  const voice = model?.voice;
  const cues = speech?.cues ?? animation.mouthCues;

  // On the local development site, speak with the newest exported checkpoint of each model.
  useEffect(() => {
    if (process.env.NODE_ENV !== 'development') return;
    const controller = new AbortController();
    import('./training/synthesize')
      .then(({ localVoices }) => localVoices(controller.signal))
      .then(voices => setModels(siteModels(voices)))
      .catch(() => { /* no local checkpoints: keep the bundled sample */ });
    return () => controller.abort();
  }, []);

  useEffect(() => () => { if (speech) URL.revokeObjectURL(speech.url); }, [speech]);

  async function playPause() {
    const player = audio.current;
    if (!player) return;
    if (!player.paused) { player.pause(); return; }
    if (player.ended) player.currentTime = 0;
    try { await player.play(); setError(''); }
    catch { setError('Couldn’t play the sample. Try downloading it instead.'); }
  }

  async function generateDemo() {
    const player = audio.current;
    if (!player) return;
    player.currentTime = 0;
    setTime(0);
    try { await player.play(); setError(''); }
    catch { setError('Couldn’t play the sample. Try downloading it instead.'); }
  }

  async function generate() {
    if (!voice) { await generateDemo(); return; }
    if (generating || !text.trim()) return;
    audio.current?.pause();
    setError('');
    setGenerating('Loading the voice…');
    try {
      const { speak } = await import('./training/synthesize');
      const result = await speak(voice.id, text, (done, total) =>
        setGenerating(total > 1 ? `Generating phrase ${Math.min(done + 1, total)} of ${total}…` : 'Generating…'));
      setTime(0);
      setDuration(result.duration);
      setSpeech({ url: URL.createObjectURL(result.audio), cues: result.cues, duration: result.duration });
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : 'Couldn’t generate audio.');
    } finally {
      setGenerating('');
    }
  }


  const progress = duration ? Math.min(100, time / duration * 100) : 0;
  const status = error || generating || (editedAudio.processing ? 'Applying audio settings…' : model
    ? `${model.name} · ${model.note}`
    : 'Plays a sample until in-browser generation is ready.');

  return (
    <div className="site">
      <header className="header">
        <a className="brand" href="/" aria-label="Oddmouth home">oddmouth</a>
        <nav className="nav-links" aria-label="Main navigation">
          {process.env.NODE_ENV === 'development' && <a className="nav-link" href="/training/">Test voice</a>}
          <a className="nav-link" href="https://github.com/farilyaz/Oddmouth" target="_blank" rel="noreferrer">
            <svg viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8Z" /></svg>
            GitHub
          </a>
          <button className="nav-link" onClick={() => about.current?.showModal()}>
            About
            <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M5 11 11 5M6 5h5v5" /></svg>
          </button>
        </nav>
      </header>

      <main>
        <div className="workspace">
          <div className="hero">
            <div className={`character ${playing ? 'speaking' : ''}`}>
              <SpeakingMouth audio={audio} cues={cues} playing={playing} time={time} duration={duration} editing={editing} sourceRate={editedAudio.speed} /><Mouth className="still-mouth" />
            </div>
            <h1>type it. hear it.</h1>
            <p className="tagline">Free, open-source text to speech.</p>
          </div>

          <section className={`studio ${more ? 'with-options' : ''}`} aria-label="Text to speech">
            <label className="sr-only" htmlFor="words">Text to speak</label>
            <textarea onFocus={() => setEditing(true)} onBlur={() => setEditing(false)} id="words" value={text} maxLength={1000} onChange={event => setText(event.target.value)} placeholder="Give me something to say." spellCheck={false} />
            {text.length > 800 && <span className="counter">{text.length.toLocaleString()} / 1,000</span>}

            {models.length > 1 && (
              <fieldset className="model-picker" disabled={Boolean(generating)}>
                <legend className="sr-only">Voice model</legend>
                {models.map(item => (
                  <label key={item.key}>
                    <input type="radio" name="model" value={item.key} checked={item.key === model?.key} onChange={() => { setChosen(item.key); setError(''); }} />
                    <span>{item.name}</span>
                  </label>
                ))}
              </fieldset>
            )}

            <div className="controls">
              <button className="play" onClick={playPause} aria-label={playing ? 'Pause audio' : 'Play audio'}>
                {playing ? <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><rect x="6" y="5" width="4" height="14" rx="1.5" /><rect x="14" y="5" width="4" height="14" rx="1.5" /></svg> : <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M8 5.5a1 1 0 0 1 1.5-.87l10 6.5a1 1 0 0 1 0 1.74l-10 6.5A1 1 0 0 1 8 18.5z" /></svg>}
              </button>
              <div className="track">
                <input type="range" min="0" max={duration} step="0.01" value={time} aria-label="Seek audio" aria-valuetext={`${clock(time)} of ${clock(duration)}`} style={{ '--progress': `${progress}%` } as CSSProperties} onChange={event => { const value = Number(event.target.value); if (audio.current) audio.current.currentTime = value; setTime(value); }} />
                <span className="time">{clock(time)} / {clock(duration)}</span>
              </div>
              <button className="icon-button" aria-label="Audio settings" aria-expanded={more} aria-controls="audio-options" onClick={() => setMore(!more)}>
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" aria-hidden="true"><path d="M4 7h10M18 7h2M4 17h4M12 17h8" /><circle cx="16" cy="7" r="2" /><circle cx="10" cy="17" r="2" /></svg>
              </button>
              <a className="icon-button" href={editedAudio.url} download="oddmouth-audio.wav" aria-label="Download audio WAV" aria-disabled={editedAudio.processing} onClick={event => { if (editedAudio.processing) event.preventDefault(); }}>
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M12 4v11m-4.5-4.5L12 15l4.5-4.5M5 19h14" /></svg>
              </a>
              <button className={`speak-button ${generating ? 'busy' : ''}`} onClick={generate} disabled={!text.trim() || editedAudio.processing || Boolean(generating)} aria-describedby="status">
                {generating ? 'Speaking…' : 'Speak'}
              </button>
            </div>

            <div className="options-drawer" inert={!more}><div><AudioOptions settings={settings} onChange={setSettings} /></div></div>
            <audio ref={audio} src={editedAudio.url} preload="metadata" onPlay={() => setPlaying(true)} onPause={event => { setPlaying(false); setTime(event.currentTarget.currentTime); }} onEnded={event => { setPlaying(false); setTime(event.currentTarget.currentTime); }} onTimeUpdate={event => setTime(event.currentTarget.currentTime)} onLoadedMetadata={event => { if (Number.isFinite(event.currentTarget.duration)) setDuration(event.currentTarget.duration); void editedAudio.loaded(event.currentTarget); }} onError={() => setError(speech ? 'The generated audio couldn’t play. Try generating again.' : 'The sample couldn’t load. Refresh and try again.')} />
          </section>
          <p id="status" className={`status ${error ? 'error' : ''}`} role="status">{status}</p>
        </div>
      </main>

      <dialog ref={about} className="about-dialog" aria-labelledby="about-title" onClick={event => { if (event.target === about.current) about.current?.close(); }}>
        <div className="dialog-top"><Mouth /><button aria-label="Close about" onClick={() => about.current?.close()}>✕</button></div>
        <h2 id="about-title">About Oddmouth</h2>
        <p>Oddmouth is free, open-source text to speech built to run on your device, right in this website, instead of on a server.</p>
        <p>The goal: download the model once, then speak offline. Your text stays with you, with no API keys, accounts or character quotas.</p>
        <p className="maker">Made by <a href="https://twitter.com/farilyaz" target="_blank" rel="noreferrer">@farilyaz</a>.</p>
        <a className="source-link" href="https://github.com/farilyaz/Oddmouth" target="_blank" rel="noreferrer"><svg viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8Z" /></svg>Source code on GitHub</a>
      </dialog>
    </div>
  );
}
