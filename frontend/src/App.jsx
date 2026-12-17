import React, { useEffect, useRef, useState } from 'react';
import { askQuestion } from './api.js';
import './App.css';

const REQUEST_TIMEOUT_MS = 310000;

function formatScore(score) {
  const num = Number(score);
  return Number.isFinite(num) ? num.toFixed(2) : String(score);
}

function App() {
  const [query, setQuery] = useState('');
  const [status, setStatus] = useState('idle');
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');

  const abortRef = useRef(null);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      if (abortRef.current) {
        abortRef.current.abort();
        abortRef.current = null;
      }
    };
  }, []);

  const isLoading = status === 'loading';
  const canSubmit = query.trim().length > 0 && !isLoading;

  function handleQueryChange(event) {
    setQuery(event.target.value);
  }

  function handleKeyDown(event) {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      if (canSubmit) {
        handleSubmit(event);
      }
    }
  }

  async function handleSubmit(event) {
    event.preventDefault();
    const trimmedQuery = query.trim();
    if (!trimmedQuery || status === 'loading') {
      return;
    }

    if (abortRef.current) {
      abortRef.current.abort();
    }

    const controller = new AbortController();
    abortRef.current = controller;

    setResult(null);
    setError('');
    setStatus('loading');

    const timerId = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

    try {
      const data = await askQuestion(trimmedQuery, { signal: controller.signal });
      if (!mountedRef.current || abortRef.current !== controller) {
        // Устаревший запрос — результат игнорируем.
        return;
      }
      setResult({
        answer: typeof data.answer === 'string' ? data.answer : '',
        sources: Array.isArray(data.sources) ? data.sources : [],
      });
      setStatus('success');
    } catch (err) {
      if (!mountedRef.current || abortRef.current !== controller) {
        // Отмена при размонтировании или устаревший запрос — молча.
        return;
      }
      if (err && err.name === 'AbortError') {
        setError('Превышено время ожидания ответа');
        setStatus('error');
      } else {
        setError(err && err.message ? err.message : 'Неизвестная ошибка');
        setStatus('error');
      }
    } finally {
      clearTimeout(timerId);
      if (abortRef.current === controller) {
        abortRef.current = null;
      }
    }
  }

  return (
    <div className="App">
      <header className="App-header">
        <h1>Вопросы по документации</h1>
        <p className="App-subtitle">
          Локальный поиск ответов по базе Markdown-документов
        </p>
      </header>

      <form className="ask-form" onSubmit={handleSubmit}>
        <textarea
          className="question-textarea"
          value={query}
          onChange={handleQueryChange}
          onKeyDown={handleKeyDown}
          placeholder="Введите ваш вопрос по документации…"
          aria-label="Ваш вопрос"
          rows={4}
          disabled={isLoading}
        />
        <button type="submit" className="ask-button" disabled={!canSubmit}>
          Спросить
        </button>
      </form>

      {isLoading && (
        <div className="loading" role="status" aria-live="polite">
          Ищу ответ…
        </div>
      )}

      {status === 'error' && error && (
        <div className="error" role="alert">
          {error}
        </div>
      )}

      {status === 'success' && result && (
        <section className="result" aria-live="polite">
          <h2 className="result-title">Ответ</h2>
          <div className="answer">{result.answer}</div>
          {result.sources.length > 0 && (
            <div className="sources">
              <h3 className="sources-title">Источники</h3>
              <ul className="sources-list">
                {result.sources.map((source, index) => (
                  <li
                    key={`${source.path}|${source.header}|${index}`}
                    className="source-item"
                  >
                    <span className="source-path">{source.path}</span>
                    <span className="source-header"> — {source.header}</span>
                    <span className="source-score">
                      {' '}(score: {formatScore(source.score)})
                    </span>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </section>
      )}
    </div>
  );
}

export default App;
