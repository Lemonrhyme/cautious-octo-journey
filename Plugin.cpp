#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>

using APVTS = juce::AudioProcessorValueTreeState;
using Arr = juce::dsp::IIR::ArrayCoefficients<float>;

static APVTS::ParameterLayout layout()
{
    APVTS::ParameterLayout l;
    auto c = [&](const char* id, const char* name, juce::StringArray items, int def) {
        l.add(std::make_unique<juce::AudioParameterChoice>(juce::ParameterID{id, 1}, name, items, def)); };
    auto f = [&](const char* id, const char* name, float lo, float hi, float def) {
        l.add(std::make_unique<juce::AudioParameterFloat>(juce::ParameterID{id, 1}, name, lo, hi, def)); };
    c("key", "Ton (Key)", {"C","C#","D","D#","E","F","F#","G","G#","A","A#","B"}, 0);
    c("scale", "Gam", {"Minor","Major","Kromatik"}, 0);
    f("tune", "Tune miktari %", 0, 100, 100);
    f("speed", "Tune hizi ms", 0, 200, 5);
    f("gate", "Gurultu kapisi dB", -80, -20, -55);
    f("lowcut", "EQ1 Low Cut Hz", 20, 200, 90);
    f("mud", "EQ1 Camur 300Hz dB", -12, 6, -3);
    f("thr", "Kompresor esik dB", -40, 0, -22);
    f("ratio", "Kompresor oran", 1, 10, 4);
    f("deess", "De-esser", 0, 1, 0.5f);
    f("sat", "Saturation", 0, 1, 0.25f);
    f("pres", "EQ2 Parlaklik 3.5k dB", -6, 9, 2);
    f("air", "EQ2 Hava 11k dB", -6, 12, 4);
    f("chorus", "Chorus", 0, 1, 0.1f);
    f("width", "Stereo genislik", 0, 1, 0.35f);
    f("dmix", "Delay miktari", 0, 0.6f, 0.15f);
    f("dfb", "Delay tekrar", 0, 0.8f, 0.3f);
    f("rmix", "Reverb miktari", 0, 1, 0.2f);
    f("rsize", "Reverb boyutu", 0, 1, 0.5f);
    f("out", "Cikis dB", -12, 12, 0);
    f("breath", "Nefes azaltma", 0, 1, 0.3f);
    f("plosive", "Patlama (P/B) kontrolu", 0, 1, 0.5f);
    c("fx", "Zaman efekti", {"Kapali","Stutter","Reverse","Scratch"}, 0);
    c("fxlen", "Efekt boyu", {"1/4","1/8","1/16"}, 1);
    f("mswidth", "Master stereo", 0, 2, 1);
    f("loud", "Loudness (limiter) dB", 0, 12, 0);
    return l;
}

struct KankaVox : juce::AudioProcessor
{
    APVTS apvts { *this, nullptr, "state", layout() };
    static constexpr unsigned N = 1u << 15;
    float ring[N] {};
    unsigned n = 0;
    float sr = 48000, period = 200, win = 800, phase = 0.5f, ratio = 1, target = 1;
    float env = 0, gateGain = 1, lp = 0, essEnv = 0;
    int hop = 0;
    size_t pos = 0;
    std::vector<float> dbl, eL, eR;
    std::vector<float> cap;
    size_t cpos = 0, t = 0;
    int lastFx = 0;
    bool voiced = false;
    float low = 0, lowEnv = 0, brGain = 1, lim = 1;
    juce::dsp::IIR::Filter<float> hp, mud, pres, air;
    juce::dsp::Compressor<float> comp;
    juce::dsp::Chorus<float> chorus;
    juce::dsp::Reverb reverb;

    KankaVox() : AudioProcessor(BusesProperties()
        .withInput("In", juce::AudioChannelSet::stereo(), true)
        .withOutput("Out", juce::AudioChannelSet::stereo(), true)) {}

    float p(const char* id) const { return apvts.getRawParameterValue(id)->load(); }
    float at(unsigned i) const { return ring[i & (N - 1)]; }
    float read(float d) const { auto i = (unsigned) d; float fr = d - (float) i;
        return at(n - i) * (1 - fr) + at(n - i - 1) * fr; }

    void filters()
    {
        *hp.coefficients = Arr::makeHighPass(sr, p("lowcut"));
        *mud.coefficients = Arr::makePeakFilter(sr, 300.0f, 1.0f, juce::Decibels::decibelsToGain(p("mud")));
        *pres.coefficients = Arr::makePeakFilter(sr, 3500.0f, 0.8f, juce::Decibels::decibelsToGain(p("pres")));
        *air.coefficients = Arr::makeHighShelf(sr, 11000.0f, 0.7f, juce::Decibels::decibelsToGain(p("air")));
    }

    void prepareToPlay(double rate, int block) override
    {
        sr = (float) rate;
        filters(); hp.reset(); mud.reset(); pres.reset(); air.reset();
        comp.prepare({rate, (juce::uint32) block, 1});
        chorus.prepare({rate, (juce::uint32) block, 2});
        reverb.prepare({rate, (juce::uint32) block, 2});
        dbl.assign((size_t) (rate * 2), 0); eL = dbl; eR = dbl; pos = 0;
        cap = dbl; cpos = 0;
    }

    // YIN perde algilama + en yakin notaya hedef
    void detect()
    {
        const int minLag = int(sr / 800), maxLag = int(sr / 70);
        float sum = 0, prev = 1, prev2 = 1, found = 0;
        bool below = false;
        for (int lag = 1; lag <= maxLag; ++lag)
        {
            float d = 0;
            for (unsigned i = 0; i < 1024; i += 2) { float x = at(n - i) - at(n - i - (unsigned) lag); d += x * x; }
            sum += d;
            float cur = sum > 1.0e-6f ? d * (float) lag / sum : 1.0f;
            if (lag >= minLag)
            {
                if (below && cur > prev)
                {
                    float den = prev2 - 2 * prev + cur;
                    found = (float) (lag - 1) + (den != 0 ? 0.5f * (prev2 - cur) / den : 0.0f);
                    break;
                }
                if (cur < 0.15f) below = true;
            }
            prev2 = prev; prev = cur;
        }
        target = 1;
        voiced = found > 0;
        if (found <= 0) return;
        period = found;
        float midi = 69 + 12 * std::log2(sr / found / 440.0f);
        const int masks[] = { 0x5AD, 0xAB5, 0xFFF };
        int mask = masks[(int) p("scale")], key = (int) p("key");
        float best = 100;
        for (int note = (int) midi - 2; note <= (int) midi + 3; ++note)
            if ((mask >> ((note - key + 120) % 12)) & 1)
                if (std::abs((float) note - midi) < std::abs(best)) best = (float) note - midi;
        target = std::pow(2.0f, best * p("tune") / 1200.0f);
    }

    void processBlock(juce::AudioBuffer<float>& buf, juce::MidiBuffer&) override
    {
        juce::ScopedNoDenormals noDenormals;
        filters();
        comp.setThreshold(p("thr")); comp.setRatio(p("ratio"));
        comp.setAttack(5); comp.setRelease(80);
        float makeup = juce::Decibels::decibelsToGain(-p("thr") * (1 - 1 / p("ratio")) * 0.5f);
        float speed = p("speed"), coef = speed < 0.1f ? 1.0f : 1 - std::exp(-1000.0f / (speed * sr));
        float gateThr = juce::Decibels::decibelsToGain(p("gate"));
        float k = 1 + p("sat") * 5, deess = p("deess");
        float lpc = 1 - std::exp(-juce::MathConstants<float>::twoPi * 6000 / sr);
        auto* L = buf.getWritePointer(0);
        auto* R = buf.getWritePointer(1);
        const int len = buf.getNumSamples();

        const float breath = p("breath"), plos = p("plosive");
        const float lowc = 1 - std::exp(-juce::MathConstants<float>::twoPi * 150 / sr);
        for (int s = 0; s < len; ++s)
        {
            float x = hp.processSample(0.5f * (L[s] + R[s]));
            low += lowc * (x - low);
            lowEnv = juce::jmax(std::abs(low), lowEnv * 0.998f);
            if (lowEnv > 0.15f) x -= low * plos * (1 - 0.15f / lowEnv);
            env = juce::jmax(std::abs(x), env * 0.999f);
            float g = env > gateThr ? 1.0f : 0.08f;
            gateGain += (g > gateGain ? 0.01f : 0.0005f) * (g - gateGain);
            float bt = (!voiced && env < 0.12f) ? 1 - 0.8f * breath : 1.0f;
            brGain += 0.003f * (bt - brGain);
            ring[++n & (N - 1)] = x * gateGain * brGain;

            if (++hop >= 512) { hop = 0; detect(); }
            ratio += coef * (target - ratio);
            win += 0.002f * (4 * period - win);
            phase += (1 - ratio) / win;
            if (target == 1) phase += 0.00005f * (0.5f - phase);
            phase -= std::floor(phase);
            float w = std::sin(juce::MathConstants<float>::pi * phase); w *= w;
            float other = phase + 0.5f; other -= std::floor(other);
            x = w * read(phase * win + 2) + (1 - w) * read(other * win + 2);

            x = comp.processSample(0, mud.processSample(x)) * makeup;
            lp += lpc * (x - lp);
            float hi = x - lp;
            essEnv = juce::jmax(std::abs(hi), essEnv * 0.995f);
            float red = essEnv > 0.05f ? 0.05f / essEnv : 1.0f;
            x = lp + hi * (1 - deess * (1 - red));
            x = std::tanh(k * x) / k;
            L[s] = R[s] = air.processSample(pres.processSample(x));
        }

        juce::dsp::AudioBlock<float> block(buf);
        juce::dsp::ProcessContextReplacing<float> ctx(block);
        chorus.setRate(0.8f); chorus.setDepth(0.25f); chorus.setCentreDelay(7);
        chorus.setMix(p("chorus")); chorus.process(ctx);

        double bpm = 120;
        if (auto* head = getPlayHead())
            if (auto info = head->getPosition())
                if (auto b = info->getBpm()) bpm = juce::jmax(30.0, *b);
        size_t size = dbl.size();
        size_t echo = juce::jmin(size - 1, (size_t) (sr * 60.0 / bpm));
        size_t haas = (size_t) (sr * 0.018f);
        float width = p("width") * 0.5f, dmix = p("dmix"), fb = p("dfb");
        const int fx = (int) p("fx");
        const size_t slice = juce::jmin(size - 1, echo >> (int) p("fxlen"));
        if (fx != lastFx) { t = 0; lastFx = fx; }
        for (int s = 0; s < len; ++s)
        {
            float mono = 0.5f * (L[s] + R[s]);
            if (fx == 0) { cap[cpos] = mono; cpos = (cpos + 1) % size; }
            else
            {
                size_t i = t++ % slice;
                float back = fx == 1 ? (float) (slice - i) : fx == 2 ? (float) (i + 1)
                    : (float) slice * (0.5f + 0.49f * std::cos(juce::MathConstants<float>::twoPi * (float) i / (float) slice));
                float fade = juce::jmin(1.0f, (float) juce::jmin(i, slice - i) / 64.0f);
                mono = cap[(cpos + size - juce::jmax((size_t) 1, (size_t) back)) % size] * fade;
                L[s] = R[s] = mono;
            }
            dbl[pos] = mono;
            float d = dbl[(pos + size - haas) % size] * width;
            float a = eL[(pos + size - echo) % size], b = eR[(pos + size - echo) % size];
            eL[pos] = mono + b * fb; eR[pos] = a * fb;
            L[s] += d + a * dmix; R[s] += b * dmix - d;
            pos = (pos + 1) % size;
        }

        juce::Reverb::Parameters rp;
        rp.roomSize = p("rsize"); rp.damping = 0.4f; rp.width = 1;
        rp.dryLevel = 0.5f; rp.wetLevel = p("rmix") * 0.4f;
        reverb.setParameters(rp); reverb.process(ctx);
        buf.applyGain(juce::Decibels::decibelsToGain(p("out")));
        const float drive = juce::Decibels::decibelsToGain(p("loud")), ceil = juce::Decibels::decibelsToGain(-1.0f);
        const float rel = 1 - std::exp(-1 / (0.08f * sr)), msw = p("mswidth");
        for (int s = 0; s < len; ++s)
        {
            float m = 0.5f * (L[s] + R[s]) * drive, side = 0.5f * (L[s] - R[s]) * drive * msw;
            float a = m + side, b = m - side, pk = juce::jmax(std::abs(a), std::abs(b));
            float want = pk > ceil ? ceil / pk : 1.0f;
            lim = want < lim ? want : lim + rel * (want - lim);
            L[s] = a * lim; R[s] = b * lim;
        }
    }

    bool isBusesLayoutSupported(const BusesLayout& b) const override {
        return b.getMainInputChannelSet() == juce::AudioChannelSet::stereo()
            && b.getMainOutputChannelSet() == juce::AudioChannelSet::stereo(); }
    void releaseResources() override {}
    const juce::String getName() const override { return "KankaVox"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 4; }
    bool hasEditor() const override { return true; }
    juce::AudioProcessorEditor* createEditor() override;

    void set(const char* id, float v) { auto* q = apvts.getParameter(id); q->setValueNotifyingHost(q->convertTo0to1(v)); }

    juce::String command(juce::String text)
    {
        auto w = text.toLowerCase();
        const char* tr[][2] = { {"\xc4\xb1","i"}, {"\xc5\x9f","s"}, {"\xc3\xa7","c"}, {"\xc4\x9f","g"}, {"\xc3\xbc","u"}, {"\xc3\xb6","o"} };
        for (auto& c : tr) w = w.replace(juce::String::fromUTF8(c[0]), c[1]);
        juce::StringArray done;
        auto preset = [&](const char* name, std::initializer_list<std::pair<const char*, float>> vals) {
            if (w.contains(name)) { for (auto& kv : vals) set(kv.first, kv.second); done.add(name); } };
        preset("trap", { {"tune",100}, {"speed",0}, {"air",4}, {"sat",0.3f}, {"rmix",0.2f}, {"dmix",0.2f}, {"width",0.4f} });
        preset("temiz", { {"tune",60}, {"speed",60}, {"sat",0}, {"chorus",0}, {"rmix",0.1f}, {"dmix",0.05f} });
        preset("karanlik", { {"air",-3}, {"pres",-2}, {"sat",0.4f}, {"rmix",0.35f} });
        float dir = (w.contains("azalt") || w.contains("daha az") || w.contains("kis") || w.contains("dusur")) ? -1.0f : 1.0f;
        struct Rule { const char* word; const char* id; float step; };
        const Rule rules[] = { {"reverb","rmix",0.1f}, {"delay","dmix",0.08f}, {"parlak","air",2}, {"camur","mud",-2},
            {"genis","mswidth",0.25f}, {"yuksek","loud",2}, {"nefes","breath",-0.25f}, {"patlama","plosive",-0.25f},
            {"gurultu","gate",-5}, {"sicak","sat",0.1f}, {"chorus","chorus",0.1f}, {"tune","speed",-10} };
        for (auto& r : rules)
            if (w.contains(r.word))
            {
                // "nefes azalt" = azaltma ayarini artir
                bool cleanup = juce::String(r.id) == "breath" || juce::String(r.id) == "plosive" || juce::String(r.id) == "gate";
                set(r.id, p(r.id) + r.step * (cleanup ? -1.0f : dir));
                done.add(r.word);
            }
        return done.isEmpty() ? juce::String("Anlamadim") : "Tamam: " + done.joinIntoString(", ");
    }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}
    void getStateInformation(juce::MemoryBlock& data) override {
        if (auto xml = apvts.copyState().createXml()) copyXmlToBinary(*xml, data); }
    void setStateInformation(const void* data, int size) override {
        if (auto xml = getXmlFromBinary(data, size)) apvts.replaceState(juce::ValueTree::fromXml(*xml)); }
};

struct Editor : juce::AudioProcessorEditor
{
    KankaVox& vox;
    juce::TextEditor box;
    juce::Label info;
    juce::GenericAudioProcessorEditor knobs;

    Editor(KankaVox& k) : juce::AudioProcessorEditor(k), vox(k), knobs(k)
    {
        box.setTextToShowWhenEmpty("Komut: trap, daha parlak, reverb azalt (Enter)", juce::Colours::grey);
        box.onReturnKey = [this] { info.setText(vox.command(box.getText()), juce::dontSendNotification); box.clear(); };
        addAndMakeVisible(box); addAndMakeVisible(info); addAndMakeVisible(knobs);
        setSize(520, 640);
    }

    void resized() override
    {
        auto r = getLocalBounds();
        box.setBounds(r.removeFromTop(36).reduced(4));
        info.setBounds(r.removeFromTop(24));
        knobs.setBounds(r);
    }
};

juce::AudioProcessorEditor* KankaVox::createEditor() { return new Editor(*this); }

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new KankaVox(); }
