document.addEventListener('DOMContentLoaded', () => {
    const API_BASE = "http://127.0.0.1:8000";

    const generateBtn = document.getElementById('generateBtn');
    const executeBtn = document.getElementById('executeBtn');
    const instructionInput = document.getElementById('instructionInput');
    const languageSelector = document.getElementById('languageSelector');

    const outputEmpty = document.getElementById('outputEmpty');
    const outputCodeWrapper = document.getElementById('outputCodeWrapper');
    const outputCode = document.getElementById('outputCode');

    const sandboxWrapper = document.getElementById('sandboxWrapper');
    const sandboxBadge = document.getElementById('sandboxBadge');
    const sandboxOutput = document.getElementById('sandboxOutput');

    const healerWrapper = document.getElementById('healerWrapper');
    const healerCode = document.getElementById('healerCode');

    let currentGeneratedCode = "";

    function setBtnLoading(isLoading) {
        if (isLoading) {
            generateBtn.classList.add('btn-loading');
            generateBtn.disabled = true;
        } else {
            generateBtn.classList.remove('btn-loading');
            generateBtn.disabled = false;
        }
    }

    generateBtn.addEventListener('click', async () => {
        const prompt = instructionInput.value.trim();
        if (!prompt) return;

        // Reset UI states
        setBtnLoading(true);
        sandboxWrapper.style.display = 'none';
        healerWrapper.style.display = 'none';
        executeBtn.style.display = 'none';
        outputEmpty.style.display = 'none';
        outputCodeWrapper.style.display = 'none';

        const lang = languageSelector.value;

        try {
            const res = await fetch(`${API_BASE}/generate`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    instruction: prompt,
                    language: lang,
                    max_tokens: 150,
                    strategy: "sample"
                })
            });
            const data = await res.json();

            if (res.ok) {
                currentGeneratedCode = data.generated_code;

                // Show in Prism.js wrapper
                outputCodeWrapper.className = `language-${lang}`;
                outputCode.className = `language-${lang}`;
                outputCode.textContent = currentGeneratedCode;
                Prism.highlightElement(outputCode);

                outputCodeWrapper.style.display = 'block';
                executeBtn.style.display = 'inline-block';
            } else {
                alert(`Error: ${data.detail || 'Unknown server error'}`);
                outputEmpty.style.display = 'flex';
            }

        } catch (e) {
            alert(`Connection Error: ${e}`);
            outputEmpty.style.display = 'flex';
        }

        setBtnLoading(false);
    });

    executeBtn.addEventListener('click', async () => {
        if (!currentGeneratedCode) return;

        // Reset Sandbox
        sandboxWrapper.style.display = 'flex';
        healerWrapper.style.display = 'none';
        sandboxBadge.className = 'badge badge-loading';
        sandboxBadge.textContent = 'EXECUTING SUBPROCESS...';
        sandboxOutput.textContent = '';
        sandboxOutput.style.color = '#cbd5e1';

        try {
            const res = await fetch(`${API_BASE}/execute`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ code: currentGeneratedCode })
            });
            const data = await res.json();

            sandboxOutput.textContent = data.output || '(No output)';

            if (data.status === 'success') {
                sandboxBadge.className = 'badge badge-success';
                sandboxBadge.textContent = '✓ EXECUTION CLEAN';
                sandboxOutput.style.color = '#10b981';
            } else {
                sandboxBadge.className = 'badge badge-error';
                sandboxBadge.textContent = '✖ ERROR CAUGHT';
                sandboxOutput.style.color = '#ef4444';

                // TRIGGER AUTO-HEALER
                triggerAutoHealer(data.output);
            }
        } catch (e) {
            sandboxBadge.className = 'badge badge-error';
            sandboxBadge.textContent = '✖ RUNTIME DISCONNECT';
            sandboxOutput.textContent = e.toString();
        }
    });

    async function triggerAutoHealer(traceback) {
        sandboxBadge.textContent = '✖ ERROR CAUGHT | INITIATING AUTO-HEAL...';

        const fixPrompt = `Fix this broken programming logic. It crashed with this Traceback Error:\n${traceback}\n\nBROKEN CODE TO FIX:\n${currentGeneratedCode}`;
        const lang = languageSelector.value;

        try {
            const res = await fetch(`${API_BASE}/generate`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    instruction: fixPrompt,
                    language: lang,
                    max_tokens: 200,
                    strategy: "greedy"
                })
            });
            const data = await res.json();

            if (res.ok) {
                healerWrapper.style.display = 'flex';
                healerCode.className = `language-${lang}`;
                healerCode.textContent = data.generated_code;
                Prism.highlightElement(healerCode);

                sandboxBadge.textContent = '✖ ERROR CAUGHT | ✨ AUTO-HEALED';
            }
        } catch (e) {
            console.error("Auto-Healer disconnected", e);
        }
    }
    async function checkHealth() {
        const modelStatus = document.getElementById('modelStatus');
        try {
            const res = await fetch(`${API_BASE}/health`);
            const data = await res.json();
            if (data.status === "ok") {
                // If model name matches 3B or large memory usage
                if (data.model_loaded) {
                    modelStatus.textContent = "3.0B Fine-Tuned Brain Active";
                    modelStatus.style.color = "#00C6FF";
                } else {
                    modelStatus.textContent = "Standby (Prototype Mode)";
                }
            }
        } catch (e) {
            modelStatus.textContent = "Neural Core Offline";
            modelStatus.style.color = "#ef4444";
        }
    }

    checkHealth();
    setInterval(checkHealth, 5000); // Check every 5s
});
