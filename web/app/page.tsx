'use client';

import { useEffect, useRef, useState } from 'react';
import Mouth from './mouth';
import SpeakingMouth from './speaking-mouth';
import animation from '../demo/lip-sync.json';
import AudioOptions from './audio-options';
import { DEFAULT_AUDIO } from './lib/audio-effects';
import { useEditedAudio } from './use-edited-audio';
import type { MouthCue } from './lib/lip-sync';
import type { Voice } from './training/synthesize';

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
  const [voice, setVoice] = useState<Voice | null>(null);
  const [speech, setSpeech] = useState<Speech | null>(null);
  const [generating, setGenerating] = useState('');
  const editedAudio = useEditedAudio(audio, speech?.url ?? SAMPLE_URL, settings, setError);
  const cues = speech?.cues ?? animation.mouthCues;

  // On the local development site, speak with the newest exported checkpoint.
  useEffect(() => {
    if (process.env.NODE_ENV !== 'development') return;
    const controller = new AbortController();
    import('./training/synthesize')
      .then(({ localVoices }) => localVoices(controller.signal))
      .then(voices => setVoice(voices[0] ?? null))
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


  return (
    <div className="site">
      <header className="header">
        <a className="brand" href="/" aria-label="Oddmouth home">oddmouth</a>
        <nav className="nav-links" aria-label="Main navigation">{process.env.NODE_ENV === 'development' && <a className="nav-link" href="/training/">Test voice</a>}<a className="nav-link" href="https://github.com/farilyaz/Oddmouth" target="_blank" rel="noreferrer">GitHub</a><button className="about-button" onClick={() => about.current?.showModal()}>About</button></nav>
      </header>

      <main>
        <div className="workspace">
          <div className="hero"><div className="intro"><h1>Free text to speech<span>for stories, scripts, and everyday ideas.</span></h1></div>
          <div className={`character ${playing ? 'speaking' : ''}`}>
            <SpeakingMouth audio={audio} cues={cues} playing={playing} time={time} duration={duration} editing={editing} sourceRate={editedAudio.speed} /><Mouth className="still-mouth" />
          </div></div>

          <section className="studio" aria-label="Text to speech">
            <div className="editor">
              <div className="editor-top"><label htmlFor="words">Your text</label></div>
              <textarea onFocus={() => setEditing(true)} onBlur={() => setEditing(false)} id="words" value={text} maxLength={1000} onChange={event => setText(event.target.value)} placeholder="Give me something to say." spellCheck={false} />
              <div className="editor-bottom"><span>{text.length.toLocaleString()} / 1,000</span><button className="generate-button" onClick={generate} disabled={!text.trim() || editedAudio.processing || Boolean(generating)} aria-describedby="demo-note"><svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" aria-hidden="true"><path d="M3 8v4m5-8v12m5-10v8m4-6v4" /></svg>{generating ? 'Working…' : 'Generate'}</button></div>
            </div>
            <div className="player">
              <button className="play" onClick={playPause} aria-label={playing ? 'Pause audio' : 'Play audio'}>
                {playing ? <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><rect x="6" y="5" width="4" height="14" rx="1" /><rect x="14" y="5" width="4" height="14" rx="1" /></svg> : <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M8 5.5a1 1 0 0 1 1.5-.87l10 6.5a1 1 0 0 1 0 1.74l-10 6.5A1 1 0 0 1 8 18.5z" /></svg>}
              </button>
              <div className="track"><span className="track-label">{playing ? 'Speaking' : 'Voice preview'}<span className="time">{clock(time)} / {clock(duration)}</span></span><input type="range" min="0" max={duration} step="0.01" value={time} aria-label="Seek audio" aria-valuetext={`${clock(time)} of ${clock(duration)}`} style={{ background: `linear-gradient(to right, #111 ${time / duration * 100}%, #e5e5e5 ${time / duration * 100}%)` }} onChange={event => { const value = Number(event.target.value); if (audio.current) audio.current.currentTime = value; setTime(value); }} /></div>
              <a className="download" href={editedAudio.url} download="oddmouth-audio.wav" aria-label="Download audio WAV" aria-disabled={editedAudio.processing} onClick={event => { if (editedAudio.processing) event.preventDefault(); }}><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M12 3v12m-4-4 4 4 4-4M5 16v4h14v-4" /></svg><span>Download</span></a>
            </div>
            <div className="more-row"><button className="more-button" aria-expanded={more} aria-controls="audio-options" onClick={() => setMore(!more)}>More<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true"><path d="m4 6 4 4 4-4" /></svg></button></div>
            {more && <AudioOptions settings={settings} onChange={setSettings} />}
            <audio ref={audio} src={editedAudio.url} preload="metadata" onPlay={() => setPlaying(true)} onPause={event => { setPlaying(false); setTime(event.currentTarget.currentTime); }} onEnded={event => { setPlaying(false); setTime(event.currentTarget.currentTime); }} onTimeUpdate={event => setTime(event.currentTarget.currentTime)} onLoadedMetadata={event => { if (Number.isFinite(event.currentTarget.duration)) setDuration(event.currentTarget.duration); void editedAudio.loaded(event.currentTarget); }} onError={() => setError(speech ? 'The generated audio couldn’t play. Try generating again.' : 'The sample couldn’t load. Please refresh and try again.')} />
          </section>
          <p id="demo-note" className="demo-note" role="status">{error || generating || (editedAudio.processing ? 'Applying audio settings...' : voice
              ? `Speaking with the local checkpoint: acoustic ${voice.acousticStep.toLocaleString()} · vocoder ${voice.vocoderStep.toLocaleString()} steps. Still training, so expect rough audio.`
              : 'Plays a sample until custom generation is ready.')}</p>
        </div>
      </main>

      <dialog ref={about} className="about-dialog" aria-labelledby="about-title" onClick={event => { if (event.target === about.current) about.current?.close(); }}>
        <div className="dialog-top"><Mouth /><button aria-label="Close about" onClick={() => about.current?.close()}>✕</button></div>
        <h2 id="about-title">About Oddmouth</h2>
        <p>Oddmouth is a free, open-source text-to-speech project. The goal is to generate speech directly in this website, using your device instead of an inference server.</p>
        <p>After the model downloads, the aim is to let you generate speech offline, keep your text on your device, and avoid API keys, accounts, and character quotas.</p>
        <p>In-browser generation is still in development. The public page plays a prerecorded sample; the local development site speaks with the newest training checkpoint, and the mouth follows the model's own timing for each sound.</p>
        <p className="maker">Made by <a href="https://twitter.com/farilyaz" target="_blank" rel="noreferrer">@farilyaz</a>.</p>
        <a href="https://github.com/farilyaz/Oddmouth" target="_blank" rel="noreferrer">Source code on GitHub</a>
      </dialog>
    </div>
  );
}
