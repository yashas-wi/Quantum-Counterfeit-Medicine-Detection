
import React, { useState } from "react";
import {
  ActivityIndicator,
  Alert,
  Image,
  SafeAreaView,
  ScrollView,
  StatusBar,
  StyleSheet,
  Text,
  TextInput,
  TouchableOpacity,
  View,
} from "react-native";
import * as ImagePicker from "expo-image-picker";

type Tab =
  | "Home"
  | "Scan"
  | "History"
  | "Quantum"
  | "Settings"
  | "Research";

type ScanRecord = {
  id: string;
  name: string;
  result: string;
  time: string;
};

const C = {
  bg: "#07111F",
  panel: "#101F31",
  panel2: "#14283A",
  border: "#24384C",
  cyan: "#69F2DC",
  white: "#F1F7FC",
  muted: "#91A5B9",
  green: "#57D69A",
  red: "#FF7777",
  amber: "#F7C66A",
};

export default function App() {
  const [tab, setTab] = useState<Tab>("Home");
  const [imageUri, setImageUri] = useState<string | null>(null);
  const [medicine, setMedicine] = useState("Sample medicine");
  const [batch, setBatch] = useState("");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<string | null>(null);
  const [history, setHistory] = useState<ScanRecord[]>([]);
  const [demo, setDemo] = useState(false);

  async function chooseImage(camera: boolean) {
    try {
      const permission = camera
        ? await ImagePicker.requestCameraPermissionsAsync()
        : await ImagePicker.requestMediaLibraryPermissionsAsync();

      if (!permission.granted) {
        Alert.alert(
          "Permission required",
          "Allow camera or photo library access in order to select a medicine package."
        );
        return;
      }

      const options = {
        mediaTypes: ["images"] as ImagePicker.MediaType[],
        allowsEditing: true,
        quality: 0.8,
      };

      const picked = camera
        ? await ImagePicker.launchCameraAsync(options)
        : await ImagePicker.launchImageLibraryAsync(options);

      if (!picked.canceled && picked.assets.length > 0) {
        setImageUri(picked.assets[0].uri);
        setResult(null);
      }
    } catch {
      Alert.alert("Unable to open", "Please try again.");
    }
  }

  async function runScan() {
    if (!imageUri) {
      Alert.alert("Medicine image required", "Capture a photo or select an image first.");
      return;
    }

    setLoading(true);
    setResult(null);
    setDemo(false);

    // Demonstration only: replace this with your backend API call.
    await new Promise<void>((resolve) => setTimeout(resolve, 1600));

    const record: ScanRecord = {
      id: String(Date.now()),
      name: medicine.trim() || "Unnamed medicine",
      result: "Demo analysis complete",
      time: new Date().toLocaleString(),
    };

    setHistory((previous) => [record, ...previous]);
    setResult("Demo analysis complete");
    setDemo(true);
    setLoading(false);
  }

  function resetScan() {
    setImageUri(null);
    setResult(null);
    setBatch("");
    setMedicine("Sample medicine");
    setDemo(false);
  }

  function Header() {
    return (
      <View style={s.header}>
        <View style={s.brandMark}>
          <Text style={{ color: C.cyan, fontSize: 23, fontWeight: "900" }}>Q</Text>
        </View>
        <View style={{ flex: 1 }}>
          <Text style={s.brand}>QUANTUMMED</Text>
          <Text style={s.brandSub}>MEDICINE AUTHENTICATION</Text>
        </View>
        <View style={s.onlinePill}>
          <View style={s.greenDot} />
          <Text style={s.onlineText}>APP READY</Text>
        </View>
      </View>
    );
  }

  function SectionTitle({
    title,
    subtitle,
  }: {
    title: string;
    subtitle?: string;
  }) {
    return (
      <View style={{ marginBottom: 14, marginTop: 8 }}>
        <Text style={s.sectionTitle}>{title}</Text>
        {subtitle ? <Text style={s.sub}>{subtitle}</Text> : null}
      </View>
    );
  }

  function Card({ children }: { children: React.ReactNode }) {
    return <View style={s.card}>{children}</View>;
  }

  function PrimaryButton({
    title,
    onPress,
    disabled = false,
  }: {
    title: string;
    onPress: () => void;
    disabled?: boolean;
  }) {
    return (
      <TouchableOpacity
        activeOpacity={0.8}
        disabled={disabled}
        onPress={onPress}
        style={[s.primaryBtn, disabled && { opacity: 0.55 }]}
      >
        <Text style={s.primaryBtnText}>{title}</Text>
      </TouchableOpacity>
    );
  }

  function HomeScreen() {
    return (
      <>
        <View style={s.hero}>
          <Text style={s.eyebrow}>HYBRID QUANTUM–CLASSICAL SYSTEM</Text>
          <Text style={s.heroTitle}>Verify medicine.{ "\n" }Build trust.</Text>
          <Text style={s.heroText}>
            A research prototype for medicine packaging analysis and
            serialization authentication.
          </Text>
          <TouchableOpacity
            style={s.heroButton}
            onPress={() => setTab("Scan")}
          >
            <Text style={s.heroButtonText}>＋  Start a new scan</Text>
          </TouchableOpacity>
          <Text style={s.disclaimer}>
            Research demonstration · Not for clinical use
          </Text>
        </View>

        <SectionTitle title="Your workspace" subtitle="Authentication overview" />
        <View style={s.statRow}>
          <View style={[s.stat, { marginRight: 8 }]}>
            <Text style={s.statValue}>{history.length}</Text>
            <Text style={s.statLabel}>SESSION SCANS</Text>
          </View>
          <View style={[s.stat, { marginLeft: 8 }]}>
            <Text style={[s.statValue, { color: C.cyan }]}>06</Text>
            <Text style={s.statLabel}>RESEARCH MODULES</Text>
          </View>
        </View>
        <SectionTitle
  title="Project objectives"
  subtitle="Explore the three objectives of our research"
 />

<TouchableOpacity
  activeOpacity={0.8}
  onPress={() => setTab("Research")}
>
  <Card>
    <View style={s.moduleRow}>
      <Text style={{ color: C.cyan, fontSize: 22 }}>01</Text>
      <View style={{ flex: 1 }}>
        <Text style={s.moduleTitle}>Research & Verification</Text>
        <Text style={s.sub}>
          Counterfeit medicine risks and limitations of existing methods.
        </Text>
      </View>
      <Text style={{ color: C.cyan, fontSize: 20 }}>›</Text>
    </View>
  </Card>
</TouchableOpacity>

<TouchableOpacity
  activeOpacity={0.8}
  onPress={() => setTab("Quantum")}
>
  <Card>
    <View style={s.moduleRow}>
      <Text style={{ color: C.cyan, fontSize: 22 }}>02</Text>
      <View style={{ flex: 1 }}>
        <Text style={s.moduleTitle}>Quantum Gate Laboratory</Text>
        <Text style={s.sub}>
          Qiskit quantum gates and circuit simulations.
        </Text>
      </View>
      <Text style={{ color: C.cyan, fontSize: 20 }}>›</Text>
    </View>
  </Card>
</TouchableOpacity>

<TouchableOpacity
  activeOpacity={0.8}
  onPress={() => setTab("Scan")}
>
  <Card>
    <View style={s.moduleRow}>
      <Text style={{ color: C.cyan, fontSize: 22 }}>03</Text>
      <View style={{ flex: 1 }}>
        <Text style={s.moduleTitle}>Image Processing Laboratory</Text>
        <Text style={s.sub}>
          Medicine packaging images and OpenCV preprocessing.
        </Text>
      </View>
      <Text style={{ color: C.cyan, fontSize: 20 }}>›</Text>
    </View>
  </Card>
</TouchableOpacity>

        <SectionTitle title="Quantum pipeline" subtitle="Proposed analysis stages" />
        {[
          ["01", "Image encoding", "NEQR / FRQI", "Prepare image representation"],
          ["02", "Frequency analysis", "QFT", "Explore texture features"],
          ["03", "Classification", "VQC / QNN", "Estimate authenticity"],
          ["04", "Serialization", "Grover search", "Verify registry records"],
          ["05", "Noise mitigation", "ZNE", "Study noisy circuit results"],
          ["06", "Benchmarking", "Quantum vs classical", "Compare evaluation metrics"],
        ].map((item) => (
          <Card key={item[0]}>
            <View style={s.moduleRow}>
              <Text style={s.moduleNumber}>{item[0]}</Text>
              <View style={{ flex: 1 }}>
                <Text style={s.moduleTitle}>{item[1]}</Text>
                <Text style={s.sub}>{item[2]} · {item[3]}</Text>
              </View>
              <Text style={{ color: C.cyan, fontSize: 19 }}>›</Text>
            </View>
          </Card>
        ))}

        <PrimaryButton title="Open quantum lab →" onPress={() => setTab("Quantum")} />
      </>
    );
  }
  function ResearchScreen() {
  return (
    <>
      <SectionTitle
        title="Research & Verification"
        subtitle="Objective 1: Study counterfeit medicine risks and existing verification methods."
      />

      <View style={s.notice}>
        <Text style={s.noticeTitle}>Why is this research important?</Text>
        <Text style={s.sub}>
          Counterfeit medicines may contain incorrect ingredients,
          incorrect dosages, harmful substances or no active ingredient.
          Their packaging may imitate genuine products.
        </Text>
      </View>

      <SectionTitle title="1. Counterfeit medicine risks" />

      <Card>
        <Text style={s.moduleTitle}>Patient safety risks</Text>
        <Text style={s.sub}>
          Fake medicines can cause treatment failure, adverse reactions
          and delays in receiving appropriate treatment.
        </Text>
      </Card>

      <Card>
        <Text style={s.moduleTitle}>Packaging manipulation</Text>
        <Text style={s.sub}>
          Counterfeit packaging may imitate brand logos, batch numbers,
          expiry dates, labels, holograms and security seals.
        </Text>
      </Card>

      <Card>
        <Text style={s.moduleTitle}>Visual inconsistencies</Text>
        <Text style={s.sub}>
          Differences in printing, alignment, texture, colours and
          security markings may provide clues for further investigation.
        </Text>
      </Card>

      <SectionTitle
        title="2. Existing verification methods"
        subtitle="Methods commonly used to examine medicine authenticity"
      />

      <Card>
        <Text style={s.moduleTitle}>Manual visual inspection</Text>
        <Text style={s.sub}>
          A pharmacist checks the packaging, label, batch number,
          expiry date and visible security features.
        </Text>
        <Text style={s.waiting}>
          Limitation: Subtle defects can be difficult to notice
          and results depend on human observation.
        </Text>
      </Card>

      <Card>
        <Text style={s.moduleTitle}>Barcode verification</Text>
        <Text style={s.sub}>
          A barcode or serialized code is scanned and compared
          with available product information.
        </Text>
        <Text style={s.waiting}>
          Limitation: A copied code may create a false sense of
          confidence unless its identity and usage are verified
          against a trusted registry.
        </Text>
      </Card>

      <Card>
        <Text style={s.moduleTitle}>Laboratory testing</Text>
        <Text style={s.sub}>
          Specialized analytical methods can examine the chemical
          composition and quality of a medicine.
        </Text>
        <Text style={s.waiting}>
          Limitation: Equipment, trained personnel, cost and
          turnaround time may restrict immediate point-of-sale use.
        </Text>
      </Card>

      <Card>
        <Text style={s.moduleTitle}>Security feature inspection</Text>
        <Text style={s.sub}>
          Holograms, seals and special printing are checked for
          expected physical characteristics.
        </Text>
        <Text style={s.waiting}>
          Limitation: Some security features can be imitated,
          and their inspection may require experience or tools.
        </Text>
      </Card>

      <SectionTitle
        title="3. Our proposed approach"
        subtitle="How QuantumMed explores these limitations"
      />

      <Card>
        <Text style={s.moduleTitle}>Mobile image capture</Text>
        <Text style={s.sub}>
          Capture medicine packaging images using a mobile device.
        </Text>
      </Card>

      <Card>
        <Text style={s.moduleTitle}>OpenCV image preprocessing</Text>
        <Text style={s.sub}>
          Prepare images using resizing, grayscale conversion,
          noise reduction and feature extraction.
        </Text>
      </Card>

      <Card>
        <Text style={s.moduleTitle}>Qiskit quantum simulation</Text>
        <Text style={s.sub}>
          Experiment with quantum gates and circuits using
          Qiskit software.
        </Text>
      </Card>

      <View style={s.notice}>
        <Text style={s.noticeTitle}>Research limitation</Text>
        <Text style={s.sub}>
          Image-based analysis is an investigative aid, not a
          replacement for laboratory testing or official medicine
          authentication. This research prototype cannot certify
          medicine safety or authenticity.
        </Text>
      </View>
    </>
  );
}

  function ScanScreen() {
    return (
      <>
        <SectionTitle
          title="Medicine scanner"
          subtitle="Capture or select a package image to begin."
        />

        <Card>
          <Text style={s.fieldLabel}>MEDICINE NAME</Text>
          <TextInput
            style={s.input}
            value={medicine}
            onChangeText={setMedicine}
            placeholder="Enter medicine name"
            placeholderTextColor={C.muted}
          />
          <Text style={s.fieldLabel}>BATCH / SERIAL NUMBER</Text>
          <TextInput
            style={s.input}
            value={batch}
            onChangeText={setBatch}
            placeholder="Enter batch number (optional)"
            placeholderTextColor={C.muted}
          />

          <View style={s.uploadBox}>
            {imageUri ? (
              <Image source={{ uri: imageUri }} style={s.preview} />
            ) : (
              <>
                <Text style={{ color: C.cyan, fontSize: 36 }}>＋</Text>
                <Text style={s.moduleTitle}>Medicine package image</Text>
                <Text style={[s.sub, { textAlign: "center" }]}>
                  Select a clear photo of the packaging or security markers.
                </Text>
              </>
            )}
          </View>

          <View style={s.buttonRow}>
            <TouchableOpacity
              style={s.secondaryBtn}
              onPress={() => chooseImage(true)}
            >
              <Text style={s.secondaryText}>Open camera</Text>
            </TouchableOpacity>
            <TouchableOpacity
              style={s.secondaryBtn}
              onPress={() => chooseImage(false)}
            >
              <Text style={s.secondaryText}>Choose photo</Text>
            </TouchableOpacity>
          </View>

          {loading ? (
            <View style={{ alignItems: "center", padding: 18 }}>
              <ActivityIndicator size="large" color={C.cyan} />
              <Text style={[s.sub, { marginTop: 12 }]}>
                Running frontend demonstration…
              </Text>
            </View>
          ) : (
            <PrimaryButton title="Run authentication demo →" onPress={runScan} />
          )}

          {result ? (
            <View style={s.resultBox}>
              <Text style={s.eyebrow}>DEMO STATUS</Text>
              <Text style={s.moduleTitle}>{result}</Text>
              <Text style={s.sub}>
                {demo
                  ? "No real authenticity verdict was calculated. Connect the backend to obtain actual analysis."
                  : ""}
              </Text>
              <PrimaryButton title="Scan another medicine" onPress={resetScan} />
            </View>
          ) : null}
        </Card>

        <Text style={s.disclaimer}>
          A selected image does not establish that a medicine is genuine or counterfeit.
        </Text>
      </>
    );
  }

  function HistoryScreen() {
    return (
      <>
        <SectionTitle title="Scan history" subtitle="Records from this app session" />
        {history.length === 0 ? (
          <Card>
            <Text style={s.moduleTitle}>No scans yet</Text>
            <Text style={s.sub}>
              Your demonstration scans will appear here. Persistent offline
              storage can be added later.
            </Text>
            <PrimaryButton title="Go to scanner →" onPress={() => setTab("Scan")} />
          </Card>
        ) : (
          history.map((item) => (
            <Card key={item.id}>
              <Text style={s.moduleTitle}>{item.name}</Text>
              <Text style={s.sub}>{item.time}</Text>
              <View style={s.historyBadge}>
                <Text style={{ color: C.amber, fontWeight: "700" }}>
                  {item.result}
                </Text>
              </View>
              <Text style={s.disclaimer}>
                Demonstration record · Not an authenticity verdict
              </Text>
            </Card>
          ))
        )}
        <TouchableOpacity
          style={s.secondaryBtn}
          onPress={() =>
            Alert.alert(
              "Session history",
              "These records are currently stored in app memory and will reset when the app restarts."
            )
          }
        >
          <Text style={s.secondaryText}>About local records</Text>
        </TouchableOpacity>
      </>
    );
  }

  function QuantumScreen() {
    const modules = [
      ["NEQR / FRQI", "Quantum image representation", "Waiting for backend"],
      ["QFT", "Frequency-domain feature analysis", "Waiting for backend"],
      ["VQC / QNN", "Parameterized quantum classifier", "Waiting for backend"],
      ["Grover", "Barcode registry search", "Waiting for backend"],
      ["ZNE", "Noise mitigation analysis", "Waiting for backend"],
    ];

    return (
      <>
        <SectionTitle
          title="Quantum laboratory"
          subtitle="Research modules and integration status"
        />
        <View style={s.notice}>
          <Text style={s.noticeTitle}>Backend not connected</Text>
          <Text style={s.sub}>
            These modules are interface placeholders. They do not run quantum
            circuits until the backend is integrated.
          </Text>
        </View>

        {modules.map((m, i) => (
          <Card key={m[0]}>
            <View style={s.moduleRow}>
              <View style={{ flex: 1 }}>
                <Text style={s.moduleTitle}>{m[0]}</Text>
                <Text style={s.sub}>{m[1]}</Text>
                <Text style={s.waiting}>○ {m[2]}</Text>
              </View>
              <Text style={{ color: C.muted }}>{String(i + 1).padStart(2, "0")}</Text>
            </View>
          </Card>
        ))}

        <SectionTitle title="Benchmark dashboard" subtitle="Awaiting measured results" />
        <Card>
          <Text style={s.moduleTitle}>Quantum vs classical</Text>
          <View style={s.metricRow}>
            <Text style={s.sub}>Accuracy</Text>
            <Text style={s.metricValue}>—</Text>
          </View>
          <View style={s.metricRow}>
            <Text style={s.sub}>Execution time</Text>
            <Text style={s.metricValue}>—</Text>
          </View>
          <View style={s.metricRow}>
            <Text style={s.sub}>Noise robustness</Text>
            <Text style={s.metricValue}>—</Text>
          </View>
          <Text style={s.disclaimer}>
            Metrics will be displayed after the API supplies experimental results.
          </Text>
        </Card>
      </>
    );
  }

  function SettingsScreen() {
    return (
      <>
        <SectionTitle title="Settings" subtitle="Application information" />
        <Card>
          <Text style={s.moduleTitle}>QuantumMed</Text>
          <Text style={s.sub}>Mobile research prototype · Frontend preview</Text>
          <View style={s.metricRow}>
            <Text style={s.sub}>Platform</Text>
            <Text style={s.metricValue}>Android / iOS</Text>
          </View>
          <View style={s.metricRow}>
            <Text style={s.sub}>Backend</Text>
            <Text style={[s.metricValue, { color: C.amber }]}>Not connected</Text>
          </View>
          <View style={s.metricRow}>
            <Text style={s.sub}>Camera / photo picker</Text>
            <Text style={[s.metricValue, { color: C.green }]}>Available</Text>
          </View>
        </Card>
        <Card>
          <Text style={s.moduleTitle}>About this project</Text>
          <Text style={s.sub}>
            Quantum Image Processing-Based Configuration for Counterfeit
            Medicine Detection.
          </Text>
        </Card>
        <Text style={s.disclaimer}>
          This prototype is for academic research and demonstration only.
          It cannot confirm the safety, quality, or authenticity of medicines.
        </Text>
      </>
    );
  }

  const tabs: { name: Tab; symbol: string }[] = [
    { name: "Home", symbol: "⌂" },
    { name: "Scan", symbol: "◎" },
    { name: "History", symbol: "◷" },
    { name: "Quantum", symbol: "⚛" },
    { name: "Settings", symbol: "⚙" },
  ];

  return (
    <SafeAreaView style={s.safe}>
      <StatusBar barStyle="light-content" backgroundColor={C.bg} />
      <Header />
      <ScrollView
        style={s.scroll}
        contentContainerStyle={s.content}
        showsVerticalScrollIndicator={false}
      >
        {tab === "Home" && <HomeScreen />}
        {tab === "Scan" && <ScanScreen />}
        {tab === "History" && <HistoryScreen />}
        {tab === "Quantum" && <QuantumScreen />}
        {tab === "Settings" && <SettingsScreen />}
        {tab === "Research" && <ResearchScreen />}
        <Text style={s.footer}>QUANTUMMED · ACADEMIC RESEARCH PROTOTYPE</Text>
      </ScrollView>

      <View style={s.tabBar}>
        {tabs.map((item) => {
          const active = tab === item.name;
          return (
            <TouchableOpacity
              key={item.name}
              style={s.tabItem}
              onPress={() => setTab(item.name)}
            >
              <Text style={[s.tabSymbol, active && { color: C.cyan }]}>
                {item.symbol}
              </Text>
              <Text style={[s.tabLabel, active && { color: C.cyan }]}>
                {item.name}
              </Text>
              {active && <View style={s.activeLine} />}
            </TouchableOpacity>
          );
        })}
      </View>
    </SafeAreaView>
  );
}

const s = StyleSheet.create({
  safe: { flex: 1, backgroundColor: C.bg },
  header: {
    flexDirection: "row",
    alignItems: "center",
    paddingHorizontal: 18,
    paddingVertical: 14,
    borderBottomWidth: 1,
    borderBottomColor: C.border,
  },
  brandMark: {
    width: 42, height: 42, borderRadius: 13,
    backgroundColor: C.panel2, borderWidth: 1, borderColor: C.cyan,
    alignItems: "center", justifyContent: "center", marginRight: 11,
  },
  brand: { color: C.white, fontSize: 15, fontWeight: "900", letterSpacing: 1.4 },
  brandSub: { color: C.muted, fontSize: 8, letterSpacing: 1.3, marginTop: 3 },
  onlinePill: {
    flexDirection: "row", alignItems: "center", gap: 5,
    borderWidth: 1, borderColor: C.border, borderRadius: 20, padding: 7,
  },
  greenDot: { width: 6, height: 6, borderRadius: 4, backgroundColor: C.green },
  onlineText: { color: C.green, fontSize: 8, fontWeight: "800" },
  scroll: { flex: 1 },
  content: { padding: 18, paddingBottom: 30 },
  hero: {
    backgroundColor: C.panel, borderColor: C.border, borderWidth: 1,
    borderRadius: 22, padding: 22, marginBottom: 25,
  },
  eyebrow: { color: C.cyan, fontSize: 10, fontWeight: "800", letterSpacing: 1.6 },
  heroTitle: { color: C.white, fontSize: 34, fontWeight: "900", lineHeight: 40, marginTop: 14 },
  heroText: { color: C.muted, fontSize: 13, lineHeight: 21, marginTop: 12 },
  heroButton: {
    backgroundColor: C.cyan, borderRadius: 12, padding: 15,
    alignItems: "center", marginTop: 22,
  },
  heroButtonText: { color: C.bg, fontWeight: "900", fontSize: 14 },
  disclaimer: { color: C.muted, fontSize: 10, lineHeight: 16, marginTop: 12 },
  sectionTitle: { color: C.white, fontSize: 20, fontWeight: "800" },
  sub: { color: C.muted, fontSize: 12, lineHeight: 19, marginTop: 5 },
  statRow: { flexDirection: "row", marginBottom: 22 },
  stat: {
    flex: 1, backgroundColor: C.panel, borderRadius: 16,
    padding: 18, borderWidth: 1, borderColor: C.border,
  },
  statValue: { color: C.white, fontSize: 29, fontWeight: "900" },
  statLabel: { color: C.muted, fontSize: 9, marginTop: 7, letterSpacing: 1 },
  card: {
    backgroundColor: C.panel, borderRadius: 16, padding: 16,
    borderWidth: 1, borderColor: C.border, marginBottom: 12,
  },
  moduleRow: { flexDirection: "row", alignItems: "center", gap: 12 },
  moduleNumber: { color: C.cyan, fontSize: 13, fontWeight: "900" },
  moduleTitle: { color: C.white, fontSize: 14, fontWeight: "800" },
  primaryBtn: {
    backgroundColor: C.cyan, padding: 15, borderRadius: 12,
    alignItems: "center", marginTop: 15,
  },
  primaryBtnText: { color: C.bg, fontWeight: "900", fontSize: 13 },
  fieldLabel: {
    color: C.muted, fontSize: 10, fontWeight: "800",
    letterSpacing: 1, marginBottom: 8, marginTop: 12,
  },
  input: {
    backgroundColor: C.bg, borderColor: C.border, borderWidth: 1,
    borderRadius: 11, color: C.white, padding: 13, fontSize: 13,
  },
  uploadBox: {
    borderWidth: 1, borderColor: C.border, borderStyle: "dashed",
    borderRadius: 14, minHeight: 155, padding: 15, marginTop: 20,
    alignItems: "center", justifyContent: "center", gap: 8,
    overflow: "hidden",
  },
  preview: { width: "100%", height: 220, borderRadius: 10, resizeMode: "contain" },
  buttonRow: { flexDirection: "row", gap: 10, marginTop: 12 },
  secondaryBtn: {
    flex: 1, borderColor: C.border, borderWidth: 1,
    backgroundColor: C.panel2, borderRadius: 11, padding: 13,
    alignItems: "center", marginTop: 10,
  },
  secondaryText: { color: C.cyan, fontSize: 12, fontWeight: "800" },
  resultBox: {
    marginTop: 18, padding: 15, borderWidth: 1,
    borderColor: C.amber, borderRadius: 13,
  },
  notice: {
    backgroundColor: "#30291A", borderColor: C.amber, borderWidth: 1,
    padding: 15, borderRadius: 14, marginBottom: 18,
  },
  noticeTitle: { color: C.amber, fontSize: 14, fontWeight: "900" },
  waiting: { color: C.amber, fontSize: 10, marginTop: 8 },
  metricRow: {
    flexDirection: "row", justifyContent: "space-between",
    alignItems: "center", paddingVertical: 12,
    borderBottomWidth: 1, borderBottomColor: C.border,
  },
  metricValue: { color: C.white, fontSize: 12, fontWeight: "800" },
  historyBadge: {
    alignSelf: "flex-start", backgroundColor: "#30291A",
    padding: 8, borderRadius: 8, marginTop: 12,
  },
  tabBar: {
    flexDirection: "row", backgroundColor: C.panel,
    borderTopWidth: 1, borderTopColor: C.border,
    paddingTop: 9, paddingBottom: 5,
  },
  tabItem: { flex: 1, alignItems: "center", paddingVertical: 5, gap: 4 },
  tabSymbol: { color: C.muted, fontSize: 21 },
  tabLabel: { color: C.muted, fontSize: 9, fontWeight: "700" },
  activeLine: { width: 18, height: 2, borderRadius: 2, backgroundColor: C.cyan },
  footer: {
    color: "#60758A", textAlign: "center", fontSize: 8,
    letterSpacing: 1.1, marginTop: 25, marginBottom: 12,
  },
});
