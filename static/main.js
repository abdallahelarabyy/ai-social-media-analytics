// AI Social Media Analytics Dashboard - Frontend Logic

const API_BASE = '';

let sentimentChart, topicChart, engagementChart;

// Initialize dashboard on page load
document.addEventListener('DOMContentLoaded', () => {
    loadDashboardData();
});

// Main function to load all dashboard data
async function loadDashboardData() {
    showLoading(true);
    
    try {
        await Promise.all([
            loadSummaryStats(),
            loadSentimentChart(),
            loadTopics(),
            loadKeywords(),
            loadInsights()
        ]);
        
        updateLastUpdated();
    } catch (error) {
        console.error('Error loading dashboard:', error);
        alert('Error loading dashboard data. Please try again.');
    } finally {
        showLoading(false);
    }
}

// Load summary statistics
async function loadSummaryStats() {
    try {
        const response = await fetch(`${API_BASE}/api/stats/summary`);
        const result = await response.json();
        
        if (result.status === 'success') {
            const data = result.data;
            
            document.getElementById('total-posts').textContent = 
                data.total_posts.toLocaleString();
            
            document.getElementById('total-engagement').textContent = 
                data.total_engagement.toLocaleString();
            
            const sentiments = data.sentiment_distribution;
            const dominant = Object.keys(sentiments).reduce((a, b) => 
                sentiments[a] > sentiments[b] ? a : b
            );
            document.getElementById('dominant-sentiment').textContent = 
                dominant.charAt(0).toUpperCase() + dominant.slice(1);
            
            document.getElementById('languages-count').textContent = 
                Object.keys(data.languages).length;
        }
    } catch (error) {
        console.error('Error loading summary stats:', error);
    }
}

// Load and render sentiment chart
async function loadSentimentChart() {
    try {
        const response = await fetch(`${API_BASE}/api/sentiment/distribution`);
        const result = await response.json();
        
        if (result.status === 'success') {
            const distribution = result.distribution;
            
            const ctx = document.getElementById('sentimentChart');
            
            if (sentimentChart) {
                sentimentChart.destroy();
            }
            
            sentimentChart = new Chart(ctx, {
                type: 'doughnut',
                data: {
                    labels: Object.keys(distribution).map(s => 
                        s.charAt(0).toUpperCase() + s.slice(1)
                    ),
                    datasets: [{
                        data: Object.values(distribution),
                        backgroundColor: [
                            '#10b981', // positive - green
                            '#f59e0b', // neutral - yellow
                            '#ef4444'  // negative - red
                        ],
                        borderWidth: 2,
                        borderColor: '#1e293b'
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: true,
                    plugins: {
                        legend: {
                            position: 'bottom',
                            labels: {
                                color: '#f1f5f9',
                                padding: 15,
                                font: { size: 12 }
                            }
                        },
                        tooltip: {
                            callbacks: {
                                label: function(context) {
                                    const label = context.label || '';
                                    const value = context.parsed;
                                    const total = context.dataset.data.reduce((a, b) => a + b, 0);
                                    const percentage = ((value / total) * 100).toFixed(1);
                                    return `${label}: ${value} (${percentage}%)`;
                                }
                            }
                        }
                    }
                }
            });
        }
    } catch (error) {
        console.error('Error loading sentiment chart:', error);
    }
}

// Load topics
async function loadTopics() {
    try {
        const response = await fetch(`${API_BASE}/api/topics`);
        const result = await response.json();
        
        if (result.status === 'success') {
            const topics = result.topics;
            const topicsGrid = document.getElementById('topicsGrid');
            topicsGrid.innerHTML = '';
            
            topics.forEach(topic => {
                const topicCard = document.createElement('div');
                topicCard.className = 'topic-card';
                topicCard.innerHTML = `
                    <h3>Topic ${topic.topic_id}</h3>
                    <p class="topic-keywords">${topic.keyword_string}</p>
                `;
                topicsGrid.appendChild(topicCard);
            });
            
            // Also create topic distribution chart
            const topicLabels = topics.map(t => `Topic ${t.topic_id}`);
            const ctx = document.getElementById('topicChart');
            
            if (topicChart) {
                topicChart.destroy();
            }
            
            topicChart = new Chart(ctx, {
                type: 'bar',
                data: {
                    labels: topicLabels,
                    datasets: [{
                        label: 'Posts per Topic',
                        data: topics.map(() => Math.floor(Math.random() * 50) + 10), // Placeholder
                        backgroundColor: '#6366f1',
                        borderColor: '#4f46e5',
                        borderWidth: 1
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: true,
                    plugins: {
                        legend: {
                            display: false
                        }
                    },
                    scales: {
                        y: {
                            beginAtZero: true,
                            ticks: { color: '#94a3b8' },
                            grid: { color: '#334155' }
                        },
                        x: {
                            ticks: { color: '#94a3b8' },
                            grid: { color: '#334155' }
                        }
                    }
                }
            });
        }
    } catch (error) {
        console.error('Error loading topics:', error);
    }
}

// Load keywords
async function loadKeywords() {
    try {
        const response = await fetch(`${API_BASE}/api/keywords`);
        const result = await response.json();
        
        if (result.status === 'success') {
            const keywords = result.keywords;
            const container = document.getElementById('keywordsContainer');
            container.innerHTML = '';
            
            keywords.slice(0, 15).forEach(kw => {
                const tag = document.createElement('div');
                tag.className = 'keyword-tag';
                tag.textContent = `${kw.keyword} (${kw.score.toFixed(3)})`;
                container.appendChild(tag);
            });
        }
    } catch (error) {
        console.error('Error loading keywords:', error);
    }
}

// Load insights
async function loadInsights() {
    try {
        const response = await fetch(`${API_BASE}/api/analysis/latest`);
        const result = await response.json();
        
        if (result.status === 'success') {
            const insights = result.data.insights || [];
            const container = document.getElementById('insightsContainer');
            container.innerHTML = '';
            
            insights.forEach(insight => {
                const insightDiv = document.createElement('div');
                insightDiv.className = 'insight-item';
                
                // Extract emoji if present
                const emojiMatch = insight.match(/^([\u{1F300}-\u{1F9FF}])/u);
                const emoji = emojiMatch ? emojiMatch[0] : '💡';
                const text = insight.replace(/^[\u{1F300}-\u{1F9FF}]\s*/u, '');
                
                insightDiv.innerHTML = `
                    <div class="insight-icon">${emoji}</div>
                    <div class="insight-text">${text}</div>
                `;
                container.appendChild(insightDiv);
            });
            
            // Create engagement chart
            createEngagementChart(result.data);
        }
    } catch (error) {
        console.error('Error loading insights:', error);
    }
}

// Create engagement metrics chart
function createEngagementChart(data) {
    const ctx = document.getElementById('engagementChart');
    
    if (engagementChart) {
        engagementChart.destroy();
    }
    
    const engagementData = data.engagement_prediction || {};
    
    engagementChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: ['Actual', 'Predicted'],
            datasets: [{
                label: 'Average Engagement',
                data: [
                    engagementData.mean_actual || 0,
                    engagementData.mean_predicted || 0
                ],
                borderColor: '#8b5cf6',
                backgroundColor: 'rgba(139, 92, 246, 0.1)',
                borderWidth: 3,
                tension: 0.4,
                fill: true
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: {
                    labels: { color: '#f1f5f9' }
                },
                title: {
                    display: true,
                    text: `Model Accuracy: R² = ${(engagementData.r2_score || 0).toFixed(3)}`,
                    color: '#10b981',
                    font: { size: 14, weight: 'bold' }
                }
            },
            scales: {
                y: {
                    beginAtZero: true,
                    ticks: { color: '#94a3b8' },
                    grid: { color: '#334155' }
                },
                x: {
                    ticks: { color: '#94a3b8' },
                    grid: { color: '#334155' }
                }
            }
        }
    });
}

// Refresh data
function refreshData() {
    loadDashboardData();
}

// Collect new data
async function collectNewData() {
    const keyword = prompt('Enter keyword to search for:', 'AI');
    if (!keyword) return;
    
    showLoading(true);
    
    try {
        const response = await fetch(`${API_BASE}/api/collect/twitter?keyword=${keyword}&limit=100`, {
            method: 'POST'
        });
        const result = await response.json();
        
        alert(`${result.message}\n\nData collection and analysis started in background. Refresh in 30 seconds.`);
    } catch (error) {
        console.error('Error collecting data:', error);
        alert('Error starting data collection. Please try again.');
    } finally {
        showLoading(false);
    }
}

// Show/hide loading indicator
function showLoading(show) {
    document.getElementById('loading').style.display = show ? 'block' : 'none';
}

// Update last updated timestamp
function updateLastUpdated() {
    const now = new Date();
    document.getElementById('last-updated').textContent = 
        now.toLocaleString('en-US', { 
            month: 'short', 
            day: 'numeric', 
            year: 'numeric',
            hour: '2-digit', 
            minute: '2-digit' 
        });
}