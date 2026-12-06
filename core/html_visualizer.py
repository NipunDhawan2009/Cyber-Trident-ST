"""
VoxSentinel — HTML/JS Audio Visualizer
Embedded generative art particle system and frequency spectrum.
"""

def get_audio_visualizer_html(base64_audio: str, mime_type: str) -> str:
    """
    Returns an HTML string containing a canvas and Web Audio API logic 
    to render real-time frequency bars and a reactive particle system.
    """
    return f"""
    <!DOCTYPE html>
    <html>
    <head>
        <style>
            body {{
                margin: 0;
                padding: 0;
                background-color: transparent;
                overflow: hidden;
                font-family: 'Inter', sans-serif;
                color: #94A3B8;
            }}
            #canvas-container {{
                position: relative;
                width: 100%;
                height: 350px;
                background: #0A0A0A;
                border-radius: 12px;
                border: 1px solid #262626;
                box-shadow: inset 0 0 40px rgba(0, 0, 0, 0.8);
                overflow: hidden;
            }}
            canvas {{
                display: block;
                width: 100%;
                height: 100%;
            }}
            .controls-overlay {{
                position: absolute;
                bottom: 15px;
                left: 20px;
                right: 20px;
                display: flex;
                align-items: center;
                gap: 15px;
                z-index: 10;
            }}
            audio {{
                width: 100%;
                height: 36px;
                outline: none;
                filter: grayscale(100%) contrast(1.1);
            }}
            #start-btn {{
                background: #171717;
                color: #FAFAFA;
                border: 1px solid #404040;
                border-radius: 8px;
                padding: 8px 16px;
                font-weight: 600;
                cursor: pointer;
                transition: all 0.2s;
            }}
            #start-btn:hover {{
                background: #262626;
                border-color: #737373;
            }}
            #overlay-msg {{
                position: absolute;
                top: 50%;
                left: 50%;
                transform: translate(-50%, -50%);
                text-align: center;
                z-index: 5;
            }}
        </style>
    </head>
    <body>
        <div id="canvas-container">
            <div id="overlay-msg">
                <button id="start-btn">Initialize Visualizer</button>
            </div>
            <canvas id="visualizer"></canvas>
            <div class="controls-overlay">
                <audio id="audio-player" controls crossorigin="anonymous">
                    <source src="data:{mime_type};base64,{base64_audio}" type="{mime_type}">
                    Your browser does not support the audio element.
                </audio>
            </div>
        </div>

        <script>
            const canvas = document.getElementById('visualizer');
            const ctx = canvas.getContext('2d');
            const audio = document.getElementById('audio-player');
            const startBtn = document.getElementById('start-btn');
            const overlayMsg = document.getElementById('overlay-msg');
            const container = document.getElementById('canvas-container');

            // Responsive canvas
            function resizeCanvas() {{
                canvas.width = container.clientWidth;
                canvas.height = container.clientHeight;
            }}
            window.addEventListener('resize', resizeCanvas);
            resizeCanvas();

            let audioCtx;
            let analyser;
            let dataArray;
            let isInitialized = false;

            // Particle System
            class Particle {{
                constructor() {{
                    this.reset();
                    this.x = Math.random() * canvas.width;
                    this.y = Math.random() * canvas.height;
                }}
                
                reset() {{
                    this.angle = Math.random() * Math.PI * 2;
                    this.radius = Math.random() * 150;
                    this.baseSpeed = Math.random() * 0.5 + 0.1;
                    this.speed = this.baseSpeed;
                    this.size = Math.random() * 2 + 1;
                    // Minimal monochrome palette
                    const colors = ['rgba(250, 250, 250, 0.75)', 'rgba(163, 163, 163, 0.65)', 'rgba(115, 115, 115, 0.6)'];
                    this.color = colors[Math.floor(Math.random() * colors.length)];
                }}

                update(bassIntensity) {{
                    // Beat drop response
                    const explosionFactor = 1 + (bassIntensity * 0.05);
                    this.speed = this.baseSpeed * explosionFactor;
                    
                    this.radius += this.speed;
                    
                    // Orbit motion
                    this.angle += 0.005;
                    
                    const centerX = canvas.width / 2;
                    const centerY = canvas.height / 2 - 20; // Slightly above center to make room for bars
                    
                    this.x = centerX + Math.cos(this.angle) * this.radius;
                    this.y = centerY + Math.sin(this.angle) * this.radius;

                    // Size pulsing
                    this.currentSize = this.size * (1 + bassIntensity * 0.02);

                    // Reset if out of bounds
                    if (this.x < 0 || this.x > canvas.width || this.y < 0 || this.y > canvas.height) {{
                        this.reset();
                        this.radius = 10; // start from center
                    }}
                }}

                draw() {{
                    ctx.beginPath();
                    ctx.arc(this.x, this.y, this.currentSize, 0, Math.PI * 2);
                    ctx.fillStyle = this.color;
                    ctx.shadowBlur = 10;
                    ctx.shadowColor = this.color;
                    ctx.fill();
                    ctx.closePath();
                    // Reset shadow for performance
                    ctx.shadowBlur = 0; 
                }}
            }}

            let particles = [];
            for(let i=0; i < 150; i++) {{
                particles.push(new Particle());
            }}

            function initAudio() {{
                if (isInitialized) return;
                
                const AudioContext = window.AudioContext || window.webkitAudioContext;
                audioCtx = new AudioContext();
                analyser = audioCtx.createAnalyser();
                
                const source = audioCtx.createMediaElementSource(audio);
                source.connect(analyser);
                analyser.connect(audioCtx.destination);
                
                analyser.fftSize = 512;
                const bufferLength = analyser.frequencyBinCount;
                dataArray = new Uint8Array(bufferLength);
                
                isInitialized = true;
                overlayMsg.style.display = 'none';
                
                audio.play();
                draw();
            }}

            startBtn.addEventListener('click', initAudio);
            
            // Also initialize if they click play on the audio control directly
            audio.addEventListener('play', () => {{
                if (!isInitialized) {{
                    initAudio();
                }}
            }});

            function draw() {{
                requestAnimationFrame(draw);
                
                // Fade out previous frame to create trails
                ctx.fillStyle = 'rgba(0, 0, 0, 0.25)';
                ctx.fillRect(0, 0, canvas.width, canvas.height);
                
                if (!isInitialized) return;
                
                analyser.getByteFrequencyData(dataArray);
                
                // Calculate bass intensity (average of lower frequencies)
                let bassSum = 0;
                const bassEndIndex = Math.floor(dataArray.length * 0.1); // first 10% of bins
                for(let i=0; i < bassEndIndex; i++) {{
                    bassSum += dataArray[i];
                }}
                const bassIntensity = bassSum / bassEndIndex;
                
                // Draw Particles
                for(let i=0; i < particles.length; i++) {{
                    particles[i].update(bassIntensity);
                    particles[i].draw();
                }}
                
                // Draw Frequency Spectrum Bars
                const barWidth = (canvas.width / dataArray.length) * 2.5;
                let barHeight;
                let x = 0;
                
                for(let i = 0; i < dataArray.length; i++) {{
                    barHeight = dataArray[i] * 0.6; // scale down slightly
                    
                    // Monochrome intensity gradient based on frequency
                    const v = Math.min(255, Math.floor(140 + (barHeight * 0.8)));
                    
                    ctx.fillStyle = `rgb(${{v}},${{v}},${{v}})`;
                    ctx.shadowBlur = 4;
                    ctx.shadowColor = `rgba(255, 255, 255, 0.35)`;
                    
                    ctx.fillRect(x, canvas.height - barHeight - 60, barWidth, barHeight); // 60px padding from bottom for audio controls
                    
                    x += barWidth + 1;
                    ctx.shadowBlur = 0;
                }}
            }}
            
            // Initial drawing loop before audio starts just to show idle particles
            function idleDraw() {{
                if (isInitialized) return;
                requestAnimationFrame(idleDraw);
                ctx.fillStyle = 'rgba(0, 0, 0, 0.25)';
                ctx.fillRect(0, 0, canvas.width, canvas.height);
                
                for(let i=0; i < particles.length; i++) {{
                    particles[i].angle += 0.002;
                    particles[i].x = canvas.width/2 + Math.cos(particles[i].angle) * particles[i].radius;
                    particles[i].y = canvas.height/2 - 20 + Math.sin(particles[i].angle) * particles[i].radius;
                    particles[i].draw();
                }}
            }}
            idleDraw();
        </script>
    </body>
    </html>
    """
