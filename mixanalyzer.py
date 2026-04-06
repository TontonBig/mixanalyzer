import streamlit as st
import numpy as np
import io, wave, tempfile, os
from scipy import signal
from scipy.fft import rfft, rfftfreq

EPS = 1e-12

st.set_page_config(
    page_title="MixAnalyzer — Analyse ton mix",
    layout="centered",
    page_icon="🎛️"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Space+Mono:wght@400;700&display=swap');
html, body, [class*="css"] { font-family: 'Space Mono', monospace !important; background-color: #0a0a0a !important; color: #f0f0f0 !important; }
.stApp { background-color: #0a0a0a; }
h1 { font-family: 'Bebas Neue', sans-serif !important; font-size: 72px !important; letter-spacing: 6px !important; color: #00aaff !important; line-height: 1 !important; }
h3 { font-family: 'Space Mono', monospace !important; font-size: 11px !important; letter-spacing: 3px !important; color: #00aaff !important; text-transform: uppercase; }
.stButton > button { width: 100% !important; background: linear-gradient(135deg, #00aaff, #0055cc) !important; color: white !important; border: none !important; border-radius: 12px !important; font-family: 'Bebas Neue', sans-serif !important; font-size: 26px !important; letter-spacing: 4px !important; padding: 18px !important; box-shadow: 0 8px 32px rgba(0,170,255,0.3) !important; }
.stSelectbox > div { background: #111 !important; }
footer { display: none !important; } #MainMenu { display: none !important; } header { display: none !important; }
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════
#  UTILS DSP
# ═══════════════════════════════════════════════════

def lin(db): return 10 ** (db / 20.0)
def dbv(v):  return 20.0 * np.log10(max(abs(float(v)), EPS))

def frames_fn(x, sr, ms=20, hop_ms=10):
    f = max(1, int(sr * ms / 1000))
    h = max(1, int(sr * hop_ms / 1000))
    n = 1 + max(0, (len(x) - f) // h)
    idx = np.clip(np.arange(f)[None, :] + np.arange(n)[:, None] * h, 0, len(x) - 1)
    return x[idx]

def rms_db_frames(x, sr, ms=20, hop_ms=10):
    return 20 * np.log10(np.sqrt(np.mean(frames_fn(x, sr, ms, hop_ms) ** 2, axis=1) + EPS))

def rms_act(x, sr):
    d = rms_db_frames(x, sr)
    a = d[d > -42]
    return float(np.percentile(a, 50)) if a.size > 5 else float(np.mean(d))

def peak_db(x):
    return float(dbv(np.max(np.abs(x))))

def crest_factor(x):
    rms = np.sqrt(np.mean(x ** 2) + EPS)
    pk  = np.max(np.abs(x)) + EPS
    return float(20 * np.log10(pk / rms))

def lufs_approx(x, sr):
    """K-weighting simplifiée (EBU R128 approx)"""
    # HPF 38 Hz
    b, a = signal.butter(2, 38.0 / (sr / 2), btype='highpass')
    xk = signal.lfilter(b, a, x)
    # High shelf +4 dB à 1500 Hz
    w0 = 2 * np.pi * 1500 / sr
    cos_w = np.cos(w0); sin_w = np.sin(w0)
    A = 10 ** (4 / 40.0); beta = np.sqrt(A)
    b0 = A * ((A+1) + (A-1)*cos_w + beta*sin_w)
    b1 = -2*A * ((A-1) + (A+1)*cos_w)
    b2 = A * ((A+1) + (A-1)*cos_w - beta*sin_w)
    a0 = (A+1) - (A-1)*cos_w + beta*sin_w
    a1 = 2 * ((A-1) - (A+1)*cos_w)
    a2 = (A+1) - (A-1)*cos_w - beta*sin_w
    xk = signal.lfilter([b0/a0, b1/a0, b2/a0], [1., a1/a0, a2/a0], xk)
    ms = np.mean(xk ** 2) + EPS
    return float(-0.691 + 10 * np.log10(ms))

def spectral_bands(x, sr):
    """Énergie relative par bande fréquentielle"""
    N = min(len(x), 65536)
    w = np.hanning(N)
    X = np.abs(rfft(x[:N] * w)) ** 2
    freqs = rfftfreq(N, 1.0 / sr)
    total = np.sum(X) + EPS
    bands = {
        'sub':        (20,    80),
        'low':        (80,    200),
        'lo_mid':     (200,   500),
        'mid':        (500,   2000),
        'presence':   (2000,  6000),
        'air':        (6000,  12000),
        'brilliance': (12000, min(20000, sr / 2 - 100)),
    }
    result = {}
    for name, (f_lo, f_hi) in bands.items():
        mask = (freqs >= f_lo) & (freqs < f_hi)
        result[name] = float(10 * np.log10(np.sum(X[mask]) / total + EPS)) if mask.sum() > 0 else -60.0
    return result

def stereo_correlation(left, right):
    l = left  - np.mean(left)
    r = right - np.mean(right)
    norm = np.sqrt(np.sum(l**2) * np.sum(r**2)) + EPS
    return float(np.sum(l * r) / norm)

def stereo_width_ms(left, right):
    mid  = (left + right) * 0.5
    side = (left - right) * 0.5
    return float(np.sqrt(np.mean(side**2) + EPS) / (np.sqrt(np.mean(mid**2) + EPS) + EPS))

def stereo_lo_correlation(left, right, sr, fc=120.0):
    """Corrélation stéréo sous fc Hz — doit être proche de 1.0"""
    b, a = signal.butter(4, min(fc, sr/2*0.95) / (sr/2), btype='lowpass')
    return stereo_correlation(signal.lfilter(b, a, left), signal.lfilter(b, a, right))

def transient_score(x, sr):
    """Score d'attaque 0–10 : mesure la netteté des transitoires"""
    hop = max(1, int(sr * 2 / 1000))
    env = np.sqrt(np.mean(frames_fn(x, sr, 5, 2) ** 2, axis=1) + EPS)
    if len(env) < 2:
        return 5.0
    rises = np.diff(env)
    rises = rises[rises > 0]
    if len(rises) == 0:
        return 0.0
    score = float(np.percentile(rises, 90)) / (float(np.mean(env)) + EPS)
    return float(min(score * 3, 10.0))

def dynamic_range_db(x, sr):
    """Écart entre parties fortes et parties douces (dB)"""
    d = rms_db_frames(x, sr, 200, 100)
    d_act = d[d > -60]
    if len(d_act) < 4:
        return 0.0
    return float(np.percentile(d_act, 95) - np.percentile(d_act, 5))

# ═══════════════════════════════════════════════════
#  ANALYSE COMPLÈTE PAR FICHIER
# ═══════════════════════════════════════════════════

def analyse_fichier(x, sr, left, right, is_stereo):
    a = {}
    a['rms']       = rms_act(x, sr)
    a['peak']      = peak_db(x)
    a['crest']     = crest_factor(x)
    a['lufs']      = lufs_approx(x, sr)
    a['dyn_range'] = dynamic_range_db(x, sr)
    a['bands']     = spectral_bands(x, sr)
    a['transients']= transient_score(x, sr)
    a['is_stereo'] = is_stereo
    if is_stereo:
        a['corr']    = stereo_correlation(left, right)
        a['width']   = stereo_width_ms(left, right)
        a['lo_corr'] = stereo_lo_correlation(left, right, sr)
    else:
        a['corr']    = 1.0
        a['width']   = 0.0
        a['lo_corr'] = 1.0
    return a

# ═══════════════════════════════════════════════════
#  DIAGNOSTICS PAR TYPE D'INSTRUMENT
# ═══════════════════════════════════════════════════

def diag_voix(a):
    d = []; b = a['bands']

    # Niveau
    if a['rms'] < -24:
        d.append(("🔴","Niveau trop bas (RMS {:.0f} dB)".format(a['rms']),
            "Ta voix est faible. Remonte le gain à la source ou ajoute un plugin de gain. Vise -18 à -10 dB RMS actif avant traitement."))
    elif a['rms'] > -8:
        d.append(("🔴","Niveau trop élevé (RMS {:.0f} dB)".format(a['rms']),
            "Risque de saturation. Baisse le gain d'entrée pour garder du headroom. Le peak ne doit pas dépasser -6 dB à l'enregistrement."))
    else:
        d.append(("🟢","Niveau correct (RMS {:.0f} dB)".format(a['rms']),
            "Dans la zone idéale pour le traitement. Bonne prise."))

    # Fréquences graves inutiles
    if b['sub'] > -20:
        d.append(("🔴","Graves parasites / bruit de pièce (20-80 Hz : {:.0f} dB)".format(b['sub']),
            "Trop d'énergie sub sur une voix — c'est du bruit de pièce ou de corps. Un HPF à 80-100 Hz est obligatoire."))
    elif b['low'] > -17:
        d.append(("🟡","Trop de graves (80-200 Hz : {:.0f} dB)".format(b['low']),
            "Énergie basse excessive. Un HPF à 120 Hz et/ou une coupe à 150 Hz nettoiera la voix."))

    # Boue lo-mid
    if b['lo_mid'] > -17:
        d.append(("🔴","Boue dans les mids (200-500 Hz : {:.0f} dB)".format(b['lo_mid']),
            "C'est ce qui rend la voix sourde et étouffée. Coupe entre 200-400 Hz avec un EQ en cloche, Q=1.5, entre -3 et -6 dB. Cherche le point le plus nasal en sweepant."))
    elif b['lo_mid'] > -21:
        d.append(("🟡","Légère accumulation lo-mid (200-500 Hz : {:.0f} dB)".format(b['lo_mid']),
            "Une petite coupe de -2 dB autour de 300 Hz peut ouvrir la voix."))

    # Présence
    if b['presence'] < -28:
        d.append(("🔴","Manque de présence (2-6 kHz : {:.0f} dB)".format(b['presence']),
            "Zone de présence très faible — la voix va se noyer dans le mix. Booste entre 3-5 kHz avec une cloche large (Q=0.8), +3 à +5 dB."))
    elif b['presence'] < -23:
        d.append(("🟡","Présence un peu faible (2-6 kHz : {:.0f} dB)".format(b['presence']),
            "Un boost de +2 dB à 3.5 kHz donnerait plus de définition et de tranchant."))
    else:
        d.append(("🟢","Bonne présence (2-6 kHz : {:.0f} dB)".format(b['presence']),
            "La zone de présence est bien représentée, la voix devrait couper dans le mix."))

    # Air
    if b['air'] < -30:
        d.append(("🟡","Manque d'air (6-12 kHz : {:.0f} dB)".format(b['air']),
            "Voix un peu fermée. Un high shelf à +2/+3 dB à partir de 10 kHz apporterait de l'espace et de la légèreté."))

    # Sibilance
    sib = b['air'] - b['presence']
    if sib > 4:
        d.append(("🔴","Sibilance excessive — S/CH durs (écart {:.0f} dB)".format(sib),
            "Les hautes fréquences dominent trop sur la présence. Un de-esser centré vers 6-8 kHz est indispensable. Threshold bas, ratio 3:1 minimum."))
    elif sib > 2:
        d.append(("🟡","Sibilance à surveiller",
            "Les S et CH sont légèrement trop présents. Un de-esser léger à 7 kHz peut suffire."))

    # Dynamique / compression
    if a['crest'] < 8:
        d.append(("🔴","Voix sur-compressée (crest factor {:.0f} dB)".format(a['crest']),
            "La voix manque de dynamique, elle semble étouffée et sans vie. Réduis le ratio ou remonte le threshold de ton compresseur."))
    elif a['crest'] > 22:
        d.append(("🟡","Dynamique trop grande (crest factor {:.0f} dB)".format(a['crest']),
            "Les niveaux varient trop. Un compresseur léger (ratio 2:1 à 3:1, attaque 20 ms, relâche 80 ms) stabiliserait la voix."))
    else:
        d.append(("🟢","Dynamique équilibrée (crest factor {:.0f} dB)".format(a['crest']),
            "Bon équilibre entre naturel et contrôlé."))

    # Peak
    if a['peak'] > -1:
        d.append(("🔴","Crêtes trop élevées (peak {:.1f} dB)".format(a['peak']),
            "Risque d'écrêtage numérique. Ajoute un limiteur True Peak à -1 dBTP en fin de chaîne."))
    return d

def diag_basse(a):
    d = []; b = a['bands']

    # Sub vs fondamentale
    sv = b['sub'] - b['low']
    if sv > 4:
        d.append(("🔴","Trop de sub (20-80 Hz : {:.0f} dB)".format(b['sub']),
            "Le sub domine trop la fondamentale. Sur de petites enceintes ou en voiture, la basse sera inaudible. Coupe sous 40 Hz, comprime le sub (ratio 6:1 à 80 Hz)."))
    elif sv < -10:
        d.append(("🟡","Manque de sub (80-200 Hz : {:.0f} dB vs sub {:.0f} dB)".format(b['low'], b['sub']),
            "La fondamentale domine trop. La basse manque de poids physique sur un bon système. Booste prudemment 60-80 Hz."))
    else:
        d.append(("🟢","Équilibre sub/fondamentale correct",
            "Bon rapport entre sub et fondamentale. Tient sur la majorité des systèmes."))

    # Boue lo-mid
    if b['lo_mid'] > -16:
        d.append(("🔴","Boue basse dans les mids (200-500 Hz : {:.0f} dB)".format(b['lo_mid']),
            "Zone lo-mid surchargée. Cette boue masque la caisse claire et les voix. Coupe à 250-400 Hz sur la basse."))

    # Mids inutiles
    if b['mid'] > -18:
        d.append(("🟡","Mids présents (500-2kHz : {:.0f} dB)".format(b['mid']),
            "Si c'est une basse électrique avec du jeu, c'est normal. Si c'est une bass synth, un LPF à 500-800 Hz peut clarifier le mix."))

    # Stéréo
    if a['is_stereo'] and a['width'] > 0.15:
        d.append(("🔴","Basse trop large en stéréo (width {:.2f})".format(a['width']),
            "La basse DOIT rester au centre. Un signal de basse stéréo déstabilise le mix et pose des problèmes en mono. Rends la basse mono."))
    if a['is_stereo'] and a['lo_corr'] < 0.85:
        d.append(("🔴","Problème de phase dans le sub (corrélation {:.2f})".format(a['lo_corr']),
            "La basse risque de s'annuler partiellement en mono. Vérifie la phase de tes micros ou de tes samples. Utilise un plugin de correction de phase."))

    # Dynamique
    if a['crest'] < 6:
        d.append(("🔴","Basse sur-compressée (crest {:.0f} dB)".format(a['crest']),
            "La basse a perdu toute dynamique. Le groove et le punch ont disparu. Réduis l'action du compresseur."))
    elif a['crest'] > 18:
        d.append(("🟡","Basse peu compressée (crest {:.0f} dB)".format(a['crest']),
            "Les variations de niveau sont importantes. Un compresseur (ratio 4:1 à 6:1, attaque 10 ms, relâche 100 ms) donnerait plus de cohérence."))
    else:
        d.append(("🟢","Dynamique basse correcte (crest {:.0f} dB)".format(a['crest']), ""))

    # Niveau
    if a['rms'] < -22:
        d.append(("🟡","Basse trop discrète (RMS {:.0f} dB)".format(a['rms']),
            "La basse risque de manquer dans le mix final. Remonte après compression."))
    return d

def diag_drums(a):
    d = []; b = a['bands']

    # Transients
    if a['transients'] < 3:
        d.append(("🔴","Transients faibles — manque de punch ({:.1f}/10)".format(a['transients']),
            "Les attaques sont molles. Sur-compression probable. Ouvre l'attaque du compresseur (> 20 ms) pour laisser passer les transitoires. Un transient shaper (attaque +3 dB) aiderait aussi."))
    elif a['transients'] < 5:
        d.append(("🟡","Transients moyens ({:.1f}/10)".format(a['transients']),
            "Le punch peut être amélioré. Un transient designer ou une compression légèrement moins agressive redonnerait de la claque."))
    else:
        d.append(("🟢","Bons transients ({:.1f}/10)".format(a['transients']),
            "Les attaques sont présentes et percutantes."))

    # Crest factor drums
    if a['crest'] < 10:
        d.append(("🔴","Drums sur-compressés (crest {:.0f} dB)".format(a['crest']),
            "Le kick et la snare ont perdu leur énergie. Ouvre les temps d'attaque du compresseur (attaque > 20 ms sur le bus drums)."))
    elif a['crest'] > 24:
        d.append(("🟡","Drums peu contrôlés (crest {:.0f} dB)".format(a['crest']),
            "Un bus compressor sur les drums (ratio 2:1, attaque 30 ms, relâche auto) colle les éléments ensemble et donne de l'énergie."))
    else:
        d.append(("🟢","Dynamique drums équilibrée (crest {:.0f} dB)".format(a['crest']),
            "Bon compromis entre punch et contrôle."))

    # Sub / kick
    if b['sub'] < -28:
        d.append(("🟡","Manque de sub sur le kick (20-80 Hz : {:.0f} dB)".format(b['sub']),
            "Le kick manque de poids physique. Booste 50-80 Hz sur le kick, ou utilise un sample avec plus de sub."))

    # Présence snare
    if b['presence'] < -26:
        d.append(("🟡","Snare peu présente (2-6 kHz : {:.0f} dB)".format(b['presence']),
            "La caisse claire manque de crack. Booste 2-4 kHz sur la snare. Un sample layer peut aussi aider."))

    # Cymbales agressives
    if b['air'] > -14:
        d.append(("🔴","Cymbales/hi-hats agressifs (6-12 kHz : {:.0f} dB)".format(b['air']),
            "Les hautes fréquences dominent trop. Un high shelf de -2 à -3 dB à 8 kHz sur le bus drums, ou une automation sur les overheads."))

    # Stéréo phase
    if a['is_stereo']:
        if a['corr'] < 0.3:
            d.append(("🔴","Problème de phase stéréo (corrélation {:.2f})".format(a['corr']),
                "Les drums risquent de s'annuler en mono. Vérifie la phase des room mics ou des overheads. Utilise un plugin de corrélation de phase."))
        if a['lo_corr'] < 0.8:
            d.append(("🔴","Sub des drums non centré (lo corr. {:.2f})".format(a['lo_corr']),
                "Le sub des drums est trop stéréo. Rends le kick mono (filtre M/S sous 80 Hz ou routing mono sur le kick)."))
    return d

def diag_guitare(a):
    d = []; b = a['bands']

    # Graves inutiles
    if b['sub'] > -22 or b['low'] > -20:
        d.append(("🔴","Graves parasites (sub {:.0f} dB / low {:.0f} dB)".format(b['sub'], b['low']),
            "La guitare n'a rien à faire sous 80 Hz. Un HPF à 80-100 Hz libère de l'espace pour la basse et le kick, sans changer le son perçu."))

    # Honky / nasale
    if b['lo_mid'] > -17:
        d.append(("🔴","Tonalité nasale / honky (200-500 Hz : {:.0f} dB)".format(b['lo_mid']),
            "Trop d'énergie lo-mid rend la guitare sonnée dans les narines. Coupe entre 250-400 Hz, -3 à -5 dB en cloche. Sweep lentement pour trouver la fréquence exacte."))
    elif b['lo_mid'] > -21:
        d.append(("🟡","Légère accumulation lo-mid (200-500 Hz : {:.0f} dB)".format(b['lo_mid']),
            "Une petite coupe de -2 dB à 300 Hz peut aérer la guitare."))

    # Corps
    if b['mid'] < -26:
        d.append(("🟡","Guitare fine, manque de corps (500-2kHz : {:.0f} dB)".format(b['mid']),
            "Booste légèrement 800 Hz - 1.2 kHz pour plus de chaleur et de corps."))

    # Présence / clarity
    if b['presence'] < -26:
        d.append(("🟡","Manque de définition (2-6 kHz : {:.0f} dB)".format(b['presence']),
            "Un boost de +2 dB à 3-4 kHz donnerait plus de tranchant et de clarté."))
    else:
        d.append(("🟢","Bonne présence guitare",
            "Zone 2-6 kHz bien représentée."))

    # Risque de masquage voix
    if b['lo_mid'] > -18 and b['mid'] > -20:
        d.append(("🔴","Risque de masquage de la voix",
            "La guitare est forte dans les mids là où la voix existe. Sculpte les mids de la guitare pour faire de la place, ou utilise un EQ dynamique déclenché par la voix."))

    # Stéréo
    if a['is_stereo'] and a['corr'] < 0.2:
        d.append(("🟡","Guitare très large (corrélation {:.2f})".format(a['corr']),
            "Si c'est du double tracking L/R intentionnel, c'est parfait. Sinon vérifie qu'il n'y a pas de problème de phase entre deux micros."))
    return d

def diag_piano_synth(a):
    d = []; b = a['bands']

    # Sub présent sur synth
    if b['sub'] > -18:
        d.append(("🟡","Sub présent (20-80 Hz : {:.0f} dB)".format(b['sub']),
            "Si ce n'est pas un bass synth, un HPF à 80-120 Hz libère de l'espace pour la basse et le kick. Souvent inaudible mais consomme de la puissance dans le mix."))

    # Boue lo-mid
    if b['lo_mid'] > -16:
        d.append(("🔴","Boue dans les mids (200-500 Hz : {:.0f} dB)".format(b['lo_mid']),
            "Zone lo-mid surchargée. Cette zone masque la voix et la basse. Sculpte -3 à -5 dB autour de 300 Hz."))

    # Étendue harmonique
    active = sum(1 for v in b.values() if v > -30)
    if active < 3:
        d.append(("🟡","Registre fréquentiel limité",
            "Le son n'occupe que peu de bandes. Ce peut être voulu (pad de fond) mais si tu veux plus de richesse, considère un légère saturation harmonique."))

    # Width excessive
    if a['is_stereo'] and a['width'] > 0.9:
        d.append(("🟡","Largeur stéréo très élevée (width {:.2f})".format(a['width']),
            "Un pad très large peut occuper tout l'espace stéréo et étouffer les autres instruments. Contrôle la largeur avec un plugin M/S."))

    # Brillance
    if b['brilliance'] > -18:
        d.append(("🟡","Hautes fréquences très présentes (>12 kHz : {:.0f} dB)".format(b['brilliance']),
            "Peut fatiguer l'oreille sur la durée. Un LPF à 16 kHz sur les claviers/pads est souvent invisible mais libère du headroom."))

    # Présence / cut
    if b['presence'] > -16:
        d.append(("🟡","Piano/Synth très présent dans les mids (2-6 kHz : {:.0f} dB)".format(b['presence']),
            "Risque de masquage de la voix dans la zone de présence. Sculpte légèrement si la voix se perd dans le mix."))
    return d

def diag_mix_complet(a):
    d = []; b = a['bands']

    # LUFS
    if a['lufs'] < -18:
        d.append(("🔴","Mix trop silencieux (LUFS {:.0f})".format(a['lufs']),
            "Très en-dessous des standards streaming. Spotify/-YouTube : -14 LUFS. Il manque environ {:.0f} dB. Un limiteur final avec plus de gain est nécessaire.".format(-14 - a['lufs'])))
    elif a['lufs'] < -16:
        d.append(("🟡","Mix légèrement sous les standards (LUFS {:.0f})".format(a['lufs']),
            "Un peu sous les -14 LUFS Spotify. Un limiteur final avec +{:.0f} dB de gain suffit.".format(-14 - a['lufs'])))
    elif a['lufs'] > -8:
        d.append(("🔴","Mix sur-limité — guerre du volume (LUFS {:.0f})".format(a['lufs']),
            "Trop fort : Spotify/Apple Music vont baisser automatiquement ton volume et tu perds de la dynamique. Vise -14 LUFS pour le streaming, -8 pour SoundCloud."))
    else:
        d.append(("🟢","Loudness dans les normes (LUFS {:.0f})".format(a['lufs']),
            "Dans les standards streaming. Bon travail sur le mastering."))

    # Headroom
    if a['peak'] > -0.3:
        d.append(("🔴","Saturation numérique possible (peak {:.1f} dB)".format(a['peak']),
            "Le mix écrête ou est très proche. Un limiteur True Peak à -1 dBTP est obligatoire avant export final."))
    elif a['peak'] > -1.5:
        d.append(("🟡","Headroom serré (peak {:.1f} dB)".format(a['peak']),
            "Ok pour le mastering, mais assure-toi d'avoir un limiteur True Peak (-1 dBTP) en fin de chaîne."))
    else:
        d.append(("🟢","Bon headroom (peak {:.1f} dB)".format(a['peak']),
            "Suffisant pour le mastering."))

    # Dynamique globale
    if a['crest'] < 6:
        d.append(("🔴","Mix sur-compressé — sans dynamique (crest {:.0f} dB)".format(a['crest']),
            "Le mix est hyper compressé. Il a perdu toute dynamique, il sonne plat et fatigue l'oreille. Réduis l'action du bus compressor et/ou du limiteur."))
    elif a['crest'] > 18:
        d.append(("🟡","Grande dynamique — mix peu collé (crest {:.0f} dB)".format(a['crest']),
            "Les parties douces et fortes ont un grand écart. Un bus compressor léger (ratio 2:1, attaque 30 ms, relâche auto) colle le mix ensemble."))
    else:
        d.append(("🟢","Bonne dynamique générale (crest {:.0f} dB)".format(a['crest']),
            "Bon équilibre entre énergie et dynamique."))

    # Stéréo
    if a['is_stereo']:
        if a['corr'] < 0.2:
            d.append(("🔴","Problème de phase critique (corrélation {:.2f})".format(a['corr']),
                "Le mix risque de s'effondrer en mono — perte de fréquences importantes. Teste en mono maintenant et vérifie chaque instrument."))
        elif a['corr'] < 0.5:
            d.append(("🟡","Compatibilité mono à vérifier (corrélation {:.2f})".format(a['corr']),
                "Teste le mix en mono pour vérifier qu'il tient. Certains éléments peuvent disparaître."))
        else:
            d.append(("🟢","Bonne compatibilité mono (corrélation {:.2f})".format(a['corr']),
                "Le mix tient bien en mono. Bon signe."))
        if a['lo_corr'] < 0.85:
            d.append(("🔴","Sub pas centré (lo corr. {:.2f} sous 120 Hz)".format(a['lo_corr']),
                "Les basses fréquences ne sont pas assez mono. Ça sonne creux sur les systèmes qui somment en mono (club, TV, téléphone). Rends kick et basse mono sous 120 Hz."))

    # Balance spectrale
    if b['lo_mid'] > -14:
        d.append(("🔴","Mix très boueux (200-500 Hz : {:.0f} dB)".format(b['lo_mid']),
            "Zone lo-mid dominante — c'est le problème n°1 des mix home studio. Coupe sur chaque instrument dans cette zone. L'additivité des coupures fait des miracles."))
    elif b['lo_mid'] > -18:
        d.append(("🟡","Légère boue dans les mids (200-500 Hz : {:.0f} dB)".format(b['lo_mid']),
            "Cette zone s'accumule facilement. Quelques coupes chirurgicales sur les instruments les plus présents dans cette zone nettoieront le mix."))

    if b['sub'] > -17:
        d.append(("🟡","Sub très présent (20-80 Hz : {:.0f} dB)".format(b['sub']),
            "Sur de petites enceintes ou au casque léger, ce sub sera inaudible. Vérifie l'équilibre sub/low sur un casque fermé."))

    if b['air'] < -28:
        d.append(("🟡","Mix fermé, manque d'air (6-12 kHz : {:.0f} dB)".format(b['air']),
            "Un high shelf à +2 dB à partir de 10 kHz sur le bus master apporterait de l'ouverture et de la clarté. Attention à ne pas rendre le mix agressif."))

    return d

# ═══════════════════════════════════════════════════
#  ANALYSE INTER-INSTRUMENTS (MASQUAGE)
# ═══════════════════════════════════════════════════

BAND_LABELS = {
    'sub':      "Sub 20-80 Hz",
    'low':      "Graves 80-200 Hz",
    'lo_mid':   "Low-mids 200-500 Hz",
    'mid':      "Mids 500-2kHz",
    'presence': "Présence 2-6kHz",
    'air':      "Air 6-12kHz",
}

def analyse_masking(stems):
    """
    stems : list de (display_name, type, measurements)
    """
    issues = []

    # Cherche les types présents (premier de chaque type)
    by_type = {}
    for nm, tp, ms in stems:
        if tp not in by_type:
            by_type[tp] = (nm, ms)

    # ── Basse vs Drums — sub clash ──────────────
    if 'Basse' in by_type and 'Drums' in by_type:
        bn, bm = by_type['Basse']
        dn, dm = by_type['Drums']
        if bm['bands']['sub'] > -22 and dm['bands']['sub'] > -22:
            issues.append(("🔴", "Clash Basse/Kick dans le sub (20-80 Hz)",
                f"{bn} ({bm['bands']['sub']:.0f} dB) et {dn} ({dm['bands']['sub']:.0f} dB) se partagent le sub. Solution : sidechain la basse sur le kick (compresseur, threshold -20 dB, ratio 4:1, attaque 1 ms). Ou fréquences complémentaires : kick à 60 Hz, basse à 80 Hz."))

    # ── Voix vs Guitare — lo-mid masquage ───────
    if 'Voix' in by_type and 'Guitare' in by_type:
        vn, vm = by_type['Voix']
        gn, gm = by_type['Guitare']
        if vm['bands']['lo_mid'] > -22 and gm['bands']['lo_mid'] > -20:
            issues.append(("🔴", "Masquage Voix/Guitare dans les lo-mids",
                f"{vn} ({vm['bands']['lo_mid']:.0f} dB) et {gn} ({gm['bands']['lo_mid']:.0f} dB) s'affrontent à 200-500 Hz. Coupe la guitare à 300 Hz (-3 dB) pour faire de la place à la voix. C'est le conflit le plus courant en rap/rock."))

    # ── Voix vs Piano — mid masquage ────────────
    if 'Voix' in by_type and 'Piano/Synth' in by_type:
        vn, vm = by_type['Voix']
        pn, pm = by_type['Piano/Synth']
        if vm['bands']['mid'] > -22 and pm['bands']['mid'] > -20:
            issues.append(("🟡", "Masquage possible Voix/Piano dans les mids",
                f"{vn} et {pn} sont tous deux forts à 500-2kHz. Essaie un EQ de sidechain sur le piano déclenché par la voix, ou sculpte les mids du piano autour de 800 Hz-1.2 kHz."))

    # ── Voix vs Drums — présence clash ──────────
    if 'Voix' in by_type and 'Drums' in by_type:
        vn, vm = by_type['Voix']
        dn, dm = by_type['Drums']
        if vm['bands']['presence'] > -22 and dm['bands']['presence'] > -20:
            issues.append(("🟡", "Voix et Snare se disputent la présence (2-6kHz)",
                f"La zone de présence est chargée des deux côtés. La snare doit être à 2-3 kHz, la voix à 3-5 kHz — essaie de les différencier légèrement en fréquence."))

    # ── Détection générale par paires ───────────
    checked = set()
    for i in range(len(stems)):
        for j in range(i + 1, len(stems)):
            na, ta, ma = stems[i]
            nb, tb, mb = stems[j]
            pair = tuple(sorted([ta, tb]))

            for band in ['lo_mid', 'mid', 'presence']:
                ea = ma['bands'][band]
                eb = mb['bands'][band]
                if ea > -20 and eb > -20 and abs(ea - eb) < 5:
                    key = (pair, band)
                    if key not in checked:
                        # Skip si déjà traité spécifiquement
                        known = [
                            ('Basse','Drums'), ('Voix','Guitare'),
                            ('Voix','Piano/Synth'), ('Voix','Drums')
                        ]
                        if tuple(sorted([ta, tb])) not in [tuple(sorted(k)) for k in known]:
                            checked.add(key)
                            issues.append(("🟡",
                                f"Masquage {ta}/{tb} — {BAND_LABELS.get(band, band)}",
                                f"{na} ({ea:.0f} dB) et {nb} ({eb:.0f} dB) s'affrontent dans la même zone. Sculpte l'un des deux pour créer de l'espace."))

    if not issues:
        issues.append(("🟢", "Aucun conflit majeur détecté",
            "Les instruments semblent bien répartis dans le spectre. Bon travail sur la séparation fréquentielle."))
    return issues

# ═══════════════════════════════════════════════════
#  UI
# ═══════════════════════════════════════════════════

st.markdown("<h1>🎛️ MIXANALYZER</h1>", unsafe_allow_html=True)
st.markdown("<p style='color:#555;font-size:11px;letter-spacing:3px;margin-top:-10px'>ANALYSE · DIAGNOSTIQUE · MASQUAGE — GRATUIT</p>", unsafe_allow_html=True)
st.markdown("<hr style='border-color:#222;margin:24px 0'>", unsafe_allow_html=True)

# ── Upload ────────────────────────────────────────
st.markdown("<h3>📂 Tes fichiers audio</h3>", unsafe_allow_html=True)
st.markdown("<p style='color:#444;font-size:11px'>Un mix stéréo complet, ou plusieurs stems séparés (voix, basse, drums...)</p>", unsafe_allow_html=True)
uploaded_files = st.file_uploader(
    "WAV · MP3 · FLAC · OGG · M4A",
    type=["wav","mp3","flac","ogg","m4a"],
    accept_multiple_files=True,
    label_visibility="visible"
)

if not uploaded_files:
    st.info("👆 Charge au moins un fichier pour commencer.")
    st.stop()

# ── Type selection ────────────────────────────────
st.markdown("<hr style='border-color:#222;margin:20px 0'>", unsafe_allow_html=True)
st.markdown("<h3>🏷️ Identifie tes fichiers</h3>", unsafe_allow_html=True)

TYPES = ["Voix", "Basse", "Drums", "Guitare", "Piano/Synth", "Mix complet"]
file_types = {}

for f in uploaded_files:
    col1, col2 = st.columns([3, 2])
    with col1:
        st.markdown(
            f"<div style='background:#111;border-radius:8px;padding:10px 14px;margin:4px 0;font-size:12px;color:#aaa;overflow:hidden;text-overflow:ellipsis;white-space:nowrap'>🎵 {f.name}</div>",
            unsafe_allow_html=True
        )
    with col2:
        file_types[f.name] = st.selectbox(
            f.name,
            TYPES,
            key=f"type_{f.name}",
            label_visibility="collapsed"
        )

st.markdown("<hr style='border-color:#222;margin:20px 0'>", unsafe_allow_html=True)

# ── Bouton analyse ────────────────────────────────
if st.button("🔍 ANALYSER MES SONS"):

    stems_data = []

    with st.spinner("Chargement et analyse des fichiers..."):
        for f in uploaded_files:
            try:
                import librosa
                suffix = "." + f.name.rsplit(".", 1)[-1]
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(f.read())
                    tmp_path = tmp.name

                y, sr = librosa.load(tmp_path, sr=44100, mono=False)
                os.unlink(tmp_path)

                if y.ndim == 1:
                    x = (y - float(np.mean(y))).astype(np.float32)
                    left = right = x
                    is_stereo = False
                else:
                    left  = (y[0] - float(np.mean(y[0]))).astype(np.float32)
                    right = (y[1] - float(np.mean(y[1]))).astype(np.float32)
                    x = ((left + right) * 0.5).astype(np.float32)
                    is_stereo = True

                meas = analyse_fichier(x, sr, left, right, is_stereo)
                stems_data.append((f.name, file_types[f.name], meas))

            except Exception as e:
                st.error(f"❌ Erreur sur {f.name} : {e}")

    if not stems_data:
        st.stop()

    # ── Résultats par fichier ─────────────────────
    st.markdown("<hr style='border-color:#222;margin:24px 0'>", unsafe_allow_html=True)

    for fname, ftype, meas in stems_data:
        st.markdown(f"<h3>🎵 {fname} — {ftype}</h3>", unsafe_allow_html=True)

        # Métriques rapides
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("RMS actif",  f"{meas['rms']:.0f} dB")
        c2.metric("Peak",       f"{meas['peak']:.1f} dB")
        c3.metric("Crest",      f"{meas['crest']:.0f} dB")
        c4.metric("LUFS ~",     f"{meas['lufs']:.0f}")
        if meas['is_stereo']:
            c5.metric("Corr. stéréo", f"{meas['corr']:.2f}")
        else:
            c5.metric("Format", "Mono")

        # Diagnostic textuel
        DIAG_FN = {
            "Voix":       diag_voix,
            "Basse":      diag_basse,
            "Drums":      diag_drums,
            "Guitare":    diag_guitare,
            "Piano/Synth":diag_piano_synth,
            "Mix complet":diag_mix_complet,
        }
        diags = DIAG_FN[ftype](meas)

        for emoji, titre, detail in diags:
            couleur = {"🔴": "#ff3c3c", "🟡": "#ff8c00", "🟢": "#00ff88"}[emoji]
            st.markdown(f"""
            <div style='background:#111;border-left:3px solid {couleur};border-radius:8px;padding:12px 16px;margin:6px 0'>
                <div style='color:{couleur};font-size:13px;font-weight:bold'>{emoji} {titre}</div>
                <div style='color:#666;font-size:11px;margin-top:4px;line-height:1.7'>{detail}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<hr style='border-color:#1a1a1a;margin:20px 0'>", unsafe_allow_html=True)

    # ── Analyse inter-instruments ─────────────────
    real_stems = [(nm, tp, ms) for nm, tp, ms in stems_data if tp != "Mix complet"]

    if len(real_stems) >= 2:
        st.markdown("<h3>⚔️ Conflits inter-instruments</h3>", unsafe_allow_html=True)
        masking = analyse_masking(real_stems)

        for emoji, titre, detail in masking:
            couleur = {"🔴": "#ff3c3c", "🟡": "#ff8c00", "🟢": "#00ff88"}[emoji]
            st.markdown(f"""
            <div style='background:#111;border-left:3px solid {couleur};border-radius:8px;padding:12px 16px;margin:6px 0'>
                <div style='color:{couleur};font-size:13px;font-weight:bold'>{emoji} {titre}</div>
                <div style='color:#666;font-size:11px;margin-top:4px;line-height:1.7'>{detail}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<hr style='border-color:#1a1a1a;margin:20px 0'>", unsafe_allow_html=True)

    # ── Footer conseil ────────────────────────────
    st.markdown("""
    <div style='background:#111;border:1px solid #1a1a1a;border-radius:12px;padding:20px;font-size:11px;color:#555;line-height:2'>
    💡 <b style='color:#888'>Note :</b> Cette analyse est basée sur des mesures DSP réelles de tes fichiers audio.
    Elle indique des zones à investiguer — tes oreilles et le contexte du mix restent les juges finaux.<br>
    🎧 Toujours vérifier sur plusieurs systèmes d'écoute (casque, enceintes, voiture, téléphone).
    </div>
    """, unsafe_allow_html=True)
