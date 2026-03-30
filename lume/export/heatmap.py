# lume/export/heatmap.py
from lume.schemas import TokenLogProbs


def generate_token_heatmap_html(
    token_probs: list[TokenLogProbs],
    output_path: str | None = None,
    title: str = "Token Heatmap Analysis",
) -> str:
    html_content = _build_html(token_probs, title)

    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html_content)

    return html_content


def _build_html(token_probs: list[TokenLogProbs], title: str) -> str:
    min_log_prob = min((t.log_prob for t in token_probs), default=-5.0)
    max_log_prob = max((t.log_prob for t in token_probs), default=0.0)
    range_log_prob = max_log_prob - min_log_prob if max_log_prob != min_log_prob else 1.0

    tokens_html = ""
    for tp in token_probs:
        normalized = (tp.log_prob - min_log_prob) / range_log_prob

        if tp.log_prob < -4.0:
            color = f"hsl(220, 80%, {20 + normalized * 30}%)"
        elif tp.log_prob < -2.0:
            color = f"hsl(220, 70%, {30 + normalized * 30}%)"
        elif tp.log_prob < 0:
            color = f"hsl(220, 60%, {40 + normalized * 30}%)"
        else:
            color = f"hsl(220, 50%, {50 + normalized * 30}%)"

        escaped_token = (
            tp.token.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
            .replace(" ", "&nbsp;")
        )

        tooltip = f"log_prob: {tp.log_prob:.4f}, position: {tp.position}"

        tokens_html += f'<span style="background-color: {color}; padding: 2px 4px; border-radius: 3px;" title="{tooltip}">{escaped_token}</span> '

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            max-width: 900px;
            margin: 40px auto;
            padding: 20px;
            background: #1a1a2e;
            color: #eee;
        }}
        h1 {{
            color: #00d4ff;
            border-bottom: 2px solid #00d4ff;
            padding-bottom: 10px;
        }}
        .heatmap-container {{
            background: #16213e;
            padding: 20px;
            border-radius: 10px;
            line-height: 2.2;
            word-wrap: break-word;
        }}
        .token {{
            display: inline;
        }}
        .legend {{
            margin-top: 20px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }}
        .legend-gradient {{
            width: 200px;
            height: 20px;
            background: linear-gradient(to right, hsl(220, 80%, 20%), hsl(220, 50%, 80%));
            border-radius: 4px;
        }}
        .legend-labels {{
            display: flex;
            justify-content: space-between;
            width: 200px;
            font-size: 12px;
            color: #aaa;
        }}
        .stats {{
            margin-top: 20px;
            padding: 15px;
            background: #0f3460;
            border-radius: 8px;
        }}
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 15px;
        }}
        .stat-item {{
            text-align: center;
        }}
        .stat-value {{
            font-size: 24px;
            font-weight: bold;
            color: #00d4ff;
        }}
        .stat-label {{
            font-size: 12px;
            color: #aaa;
        }}
    </style>
</head>
<body>
    <h1>{title}</h1>
    
    <div class="stats">
        <div class="stats-grid">
            <div class="stat-item">
                <div class="stat-value">{len(token_probs)}</div>
                <div class="stat-label">Total Tokens</div>
            </div>
            <div class="stat-item">
                <div class="stat-value">{sum(tp.log_prob for tp in token_probs) / len(token_probs):.3f}</div>
                <div class="stat-label">Avg Log Prob</div>
            </div>
            <div class="stat-item">
                <div class="stat-value">{max_log_prob:.3f}</div>
                <div class="stat-label">Max Log Prob</div>
            </div>
        </div>
    </div>
    
    <h2 style="color: #00d4ff; margin-top: 30px;">Token Analysis</h2>
    <div class="heatmap-container">
        {tokens_html}
    </div>
    
    <div class="legend">
        <div>
            <div style="color: #aaa; font-size: 14px; margin-bottom: 5px;">Entropy (Low → High)</div>
            <div class="legend-gradient"></div>
            <div class="legend-labels">
                <span>Low</span>
                <span>Medium</span>
                <span>High</span>
            </div>
        </div>
    </div>
    
    <div style="margin-top: 30px; padding: 15px; background: #0f3460; border-radius: 8px; font-size: 14px;">
        <p style="margin: 0; color: #aaa;">
            <strong style="color: #00d4ff;">Interpretation:</strong> 
            Blue shading indicates token probability. Darker blue (lower entropy) suggests more predictable tokens, 
            which may indicate AI-generated text. Lighter blue (higher entropy) suggests more surprising tokens, 
            typical of human writing.
        </p>
    </div>
</body>
</html>"""
