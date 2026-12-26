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

struct GoddHydra : juce::AudioProcessor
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
    std::atomic<float> inLevel { 0.0f }, outLevel { 0.0f };
    std::vector<float> cap;
    size_t cpos = 0, t = 0;
    int lastFx = 0;
    bool voiced = false;
    float low = 0, lowEnv = 0, brGain = 1, lim = 1;
    juce::dsp::IIR::Filter<float> hp, mud, pres, air;
    juce::dsp::Compressor<float> comp;
    juce::dsp::Chorus<float> chorus;
    juce::dsp::Reverb reverb;

    GoddHydra() : AudioProcessor(BusesProperties()
        .withInput("In", juce::AudioChannelSet::stereo(), true)
        .withOutput("Out", juce::AudioChannelSet::stereo(), true)) {}

    float p(const char* id) const { auto* v = apvts.getRawParameterValue(id); return v ? v->load() : 0.0f; }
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
        if (buf.getNumChannels() < 2) return;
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
        inLevel = buf.getMagnitude(0, len);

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
        outLevel = buf.getMagnitude(0, len);
    }

    bool isBusesLayoutSupported(const BusesLayout& b) const override {
        return b.getMainInputChannelSet() == juce::AudioChannelSet::stereo()
            && b.getMainOutputChannelSet() == juce::AudioChannelSet::stereo(); }
    void releaseResources() override {}
    const juce::String getName() const override { return "GoddHydra"; }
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

namespace col
{
    const juce::Colour bg(0xff0d0b12), panel(0xff17141f), edge(0xff2a2438), accent(0xffa77bff),
                       glow(0xff6f3dff), text(0xffcfc6e6), dim(0xff7d7596);
}

struct HydraLook : juce::LookAndFeel_V4
{
    HydraLook()
    {
        setColour(juce::Slider::rotarySliderFillColourId, col::accent);
        setColour(juce::Slider::rotarySliderOutlineColourId, col::edge);
        setColour(juce::ComboBox::backgroundColourId, col::panel);
        setColour(juce::ComboBox::textColourId, col::text);
        setColour(juce::ComboBox::outlineColourId, col::edge);
        setColour(juce::TextEditor::backgroundColourId, col::panel);
        setColour(juce::TextEditor::textColourId, col::text);
        setColour(juce::TextEditor::outlineColourId, col::edge);
        setColour(juce::Label::textColourId, col::dim);
    }
    void drawRotarySlider(juce::Graphics& g, int x, int y, int w, int h, float pos, float a0, float a1, juce::Slider&) override
    {
        auto r = juce::Rectangle<float>((float) x, (float) y, (float) w, (float) h).reduced(6);
        float d = juce::jmin(r.getWidth(), r.getHeight()), rad = d * 0.5f;
        auto c = r.getCentre();
        float ang = a0 + pos * (a1 - a0);
        g.setColour(col::panel.brighter(0.08f));
        g.fillEllipse(c.x - rad * 0.72f, c.y - rad * 0.72f, rad * 1.44f, rad * 1.44f);
        juce::Path track, val;
        track.addCentredArc(c.x, c.y, rad, rad, 0, a0, a1, true);
        val.addCentredArc(c.x, c.y, rad, rad, 0, a0, ang, true);
        g.setColour(col::edge);
        g.strokePath(track, juce::PathStrokeType(3.0f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
        g.setColour(col::glow.withAlpha(0.35f));
        g.strokePath(val, juce::PathStrokeType(7.0f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
        g.setColour(col::accent);
        g.strokePath(val, juce::PathStrokeType(3.0f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
        juce::Path tick;
        tick.addRoundedRectangle(-1.5f, -rad * 0.68f, 3.0f, rad * 0.32f, 1.5f);
        g.setColour(juce::Colours::white);
        g.fillPath(tick, juce::AffineTransform::rotation(ang).translated(c.x, c.y));
    }
};

struct Knob : juce::Component
{
    juce::Slider s { juce::Slider::RotaryHorizontalVerticalDrag, juce::Slider::TextBoxBelow };
    juce::Label l;
    std::unique_ptr<APVTS::SliderAttachment> att;
    Knob(APVTS& a, const char* id, const char* name)
    {
        s.setTextBoxStyle(juce::Slider::TextBoxBelow, false, 64, 16);
        s.setColour(juce::Slider::textBoxTextColourId, col::text);
        s.setColour(juce::Slider::textBoxOutlineColourId, juce::Colours::transparentBlack);
        s.setDoubleClickReturnValue(true, a.getParameter(id)->convertFrom0to1(a.getParameter(id)->getDefaultValue()));
        l.setText(name, juce::dontSendNotification);
        l.setJustificationType(juce::Justification::centred);
        l.setFont(juce::FontOptions(11.0f));
        addAndMakeVisible(s); addAndMakeVisible(l);
        att = std::make_unique<APVTS::SliderAttachment>(a, id, s);
    }
    void resized() override { auto r = getLocalBounds(); l.setBounds(r.removeFromBottom(14)); s.setBounds(r); }
};

struct Choice : juce::Component
{
    juce::ComboBox c;
    juce::Label l;
    std::unique_ptr<APVTS::ComboBoxAttachment> att;
    Choice(APVTS& a, const char* id, const char* name)
    {
        if (auto* pc = dynamic_cast<juce::AudioParameterChoice*>(a.getParameter(id)))
            c.addItemList(pc->choices, 1);
        l.setText(name, juce::dontSendNotification);
        l.setJustificationType(juce::Justification::centred);
        l.setFont(juce::FontOptions(11.0f));
        addAndMakeVisible(c); addAndMakeVisible(l);
        att = std::make_unique<APVTS::ComboBoxAttachment>(a, id, c);
    }
    void resized() override { auto r = getLocalBounds(); l.setBounds(r.removeFromBottom(14)); c.setBounds(r.withSizeKeepingCentre(r.getWidth() - 8, 26)); }
};

struct Group : juce::Component
{
    juce::String title;
    juce::OwnedArray<juce::Component> items;
    int cols;
    Group(juce::String t, int c) : title(t), cols(c) {}
    ~Group() override { removeAllChildren(); }
    void add(juce::Component* k) { items.add(k); addAndMakeVisible(k); }
    void paint(juce::Graphics& g) override
    {
        auto r = getLocalBounds().toFloat().reduced(2);
        g.setColour(col::panel); g.fillRoundedRectangle(r, 8);
        g.setColour(col::edge);  g.drawRoundedRectangle(r, 8, 1.2f);
        g.setColour(col::accent); g.setFont(juce::Font(juce::FontOptions(12.0f)).boldened());
        g.drawText(title, getLocalBounds().removeFromTop(24).withTrimmedLeft(12), juce::Justification::centredLeft);
    }
    void resized() override
    {
        auto r = getLocalBounds().withTrimmedTop(24).reduced(6);
        int rows = (items.size() + cols - 1) / cols, cw = r.getWidth() / cols, rh = r.getHeight() / juce::jmax(1, rows);
        for (int i = 0; i < items.size(); ++i)
            items[i]->setBounds(r.getX() + (i % cols) * cw, r.getY() + (i / cols) * rh, cw, rh);
    }
};

struct Editor : juce::AudioProcessorEditor, juce::Timer
{
    GoddHydra& vox;
    HydraLook look;
    juce::TextEditor box;
    juce::Label info;
    juce::OwnedArray<Group> groups;
    float inL = 0, outL = 0, curve[64] {};

    Editor(GoddHydra& k) : juce::AudioProcessorEditor(k), vox(k)
    {
        setLookAndFeel(&look);
        auto& a = vox.apvts;
        auto grp = [&](const char* t, int cols) { auto* g = new Group(t, cols); groups.add(g); addAndMakeVisible(g); return g; };
        auto kn = [&](Group* g, const char* id, const char* n) { g->add(new Knob(a, id, n)); };
        auto ch = [&](Group* g, const char* id, const char* n) { g->add(new Choice(a, id, n)); };

        auto* g1 = grp("TEMIZLIK", 2);  kn(g1, "gate", "Gate"); kn(g1, "breath", "Nefes"); kn(g1, "plosive", "Patlama"); kn(g1, "deess", "De-Ess");
        auto* g2 = grp("AUTOTUNE", 3);  ch(g2, "key", "Ton"); ch(g2, "scale", "Gam"); kn(g2, "tune", "Miktar"); kn(g2, "speed", "Hiz");
        auto* g3 = grp("EQ", 4);        kn(g3, "lowcut", "Low Cut"); kn(g3, "mud", "Camur"); kn(g3, "pres", "Parlak"); kn(g3, "air", "Hava");
        auto* g4 = grp("DINAMIK", 2);   kn(g4, "thr", "Esik"); kn(g4, "ratio", "Oran"); kn(g4, "sat", "Drive");
        auto* g5 = grp("MEKAN", 2);     kn(g5, "rmix", "Reverb"); kn(g5, "rsize", "Boyut"); kn(g5, "dmix", "Delay"); kn(g5, "dfb", "Tekrar");
        auto* g6 = grp("KARAKTER", 2);  kn(g6, "chorus", "Chorus"); kn(g6, "width", "Genislik");
        auto* g7 = grp("ZAMAN", 2);     ch(g7, "fx", "Efekt"); ch(g7, "fxlen", "Boy");
        auto* g8 = grp("MASTER", 3);    kn(g8, "mswidth", "Stereo"); kn(g8, "loud", "Loudness"); kn(g8, "out", "Cikis");

        box.setTextToShowWhenEmpty("Komut yaz: trap, daha parlak, reverb azalt  (Enter)", col::dim);
        box.onReturnKey = [this] { info.setText(vox.command(box.getText()), juce::dontSendNotification); box.clear(); };
        info.setColour(juce::Label::textColourId, col::accent);
        addAndMakeVisible(box); addAndMakeVisible(info);
        setSize(1100, 700);
        startTimerHz(30);
    }
    ~Editor() override { stopTimer(); setLookAndFeel(nullptr); removeAllChildren(); groups.clear(); }

    void timerCallback() override
    {
        float i = vox.inLevel.load(), o = vox.outLevel.load();
        inL = juce::jmax(i, inL * 0.9f); outL = juce::jmax(o, outL * 0.9f);
        repaint();
    }

    void paint(juce::Graphics& g) override
    {
        g.fillAll(col::bg);
        auto frame = getLocalBounds().toFloat().reduced(4);
        g.setColour(col::glow.withAlpha(0.25f)); g.drawRoundedRectangle(frame, 14, 5);
        g.setColour(col::accent.withAlpha(0.8f)); g.drawRoundedRectangle(frame, 14, 1.5f);

        g.setColour(col::text); g.setFont(juce::Font(juce::FontOptions(22.0f)).boldened());
        g.drawText("G O D D H Y D R A", 20, 12, 300, 30, juce::Justification::centredLeft);

        auto meter = [&](juce::Rectangle<float> r, float v, const char* n)
        {
            g.setColour(col::panel); g.fillRoundedRectangle(r, 3);
            float h = r.getHeight() * juce::jlimit(0.0f, 1.0f, std::pow(v, 0.5f));
            g.setColour(v > 0.9f ? juce::Colours::red : col::accent);
            g.fillRoundedRectangle(r.withTop(r.getBottom() - h), 3);
            g.setColour(col::dim); g.setFont(juce::FontOptions(10.0f));
            g.drawText(n, r.translated(0, r.getHeight() + 2).withHeight(12).expanded(8, 0), juce::Justification::centred);
        };
        meter({ (float) getWidth() - 56, 60, 10, 440 }, inL, "IN");
        meter({ (float) getWidth() - 34, 60, 10, 440 }, outL, "OUT");

        // orta ekran: EQ egrisi
        auto eq = eqArea.toFloat();
        g.setColour(col::panel); g.fillRoundedRectangle(eq, 8);
        g.setColour(col::edge); g.drawRoundedRectangle(eq, 8, 1.2f);
        juce::Path p;
        for (int i = 0; i < 64; ++i)
        {
            float fx = (float) i / 63.0f, hz = 20.0f * std::pow(1000.0f, fx);
            float db = 0;
            db -= 12.0f * juce::jmax(0.0f, std::log2(vox.p("lowcut") / hz));
            db += vox.p("mud") * std::exp(-std::pow(std::log2(hz / 300.0f), 2) * 1.5f);
            db += vox.p("pres") * std::exp(-std::pow(std::log2(hz / 3500.0f), 2) * 1.2f);
            db += vox.p("air") / (1.0f + std::exp(-(std::log2(hz / 11000.0f)) * 3.0f));
            float y = juce::jlimit(eq.getY() + 4, eq.getBottom() - 4, eq.getCentreY() - db * eq.getHeight() / 36.0f);
            float x = eq.getX() + fx * eq.getWidth();
            i == 0 ? p.startNewSubPath(x, y) : p.lineTo(x, y);
        }
        g.setColour(col::glow.withAlpha(0.4f)); g.strokePath(p, juce::PathStrokeType(6));
        g.setColour(col::accent); g.strokePath(p, juce::PathStrokeType(2.2f));
        g.setColour(col::edge); g.drawHorizontalLine((int) eq.getCentreY(), eq.getX() + 4, eq.getRight() - 4);
        g.setColour(col::dim); g.setFont(juce::FontOptions(10.0f));
        g.drawText("EQ  20 Hz  -  20 kHz", eq.reduced(8).toNearestInt(), juce::Justification::topLeft);
    }

    juce::Rectangle<int> eqArea;

    void resized() override
    {
        if (groups.size() < 8) return;
        auto r = getLocalBounds().reduced(14);
        auto top = r.removeFromTop(44);
        box.setBounds(top.removeFromRight(420).reduced(0, 6));
        info.setBounds(top.removeFromRight(220));
        r.removeFromRight(62);
        r.removeFromTop(8);
        int colW = r.getWidth() / 4;
        auto left = r.removeFromLeft(colW), right = r.removeFromRight(colW), mid = r;
        groups[0]->setBounds(left.removeFromTop(left.getHeight() / 2));
        groups[1]->setBounds(left);
        groups[3]->setBounds(right.removeFromTop(right.getHeight() / 2));
        groups[7]->setBounds(right);
        eqArea = mid.removeFromTop(mid.getHeight() * 36 / 100).reduced(2);
        groups[2]->setBounds(mid.removeFromTop(mid.getHeight() * 50 / 100));
        auto low = mid;
        int w = low.getWidth() / 3;
        groups[4]->setBounds(low.removeFromLeft(w));
        groups[5]->setBounds(low.removeFromLeft(w));
        groups[6]->setBounds(low);
    }
};

juce::AudioProcessorEditor* GoddHydra::createEditor() { return new Editor(*this); }

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new GoddHydra(); }
