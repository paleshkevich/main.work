/**
 * HTTP-клиент фронтенда.
 * Обращается к backend строго по относительному пути /api (same-origin через
 * nginx, ADR-010). Хост и порт не задаются. Таймаут не контролируется здесь:
 * отмену запроса инициирует вызывающий код через signal.
 */

const ASK_ENDPOINT = '/api/ask';

/**
 * Извлекает человекочитаемое сообщение из поля detail тела ошибки.
 * Возвращает строку или null, если сообщение извлечь не удалось.
 */
function extractDetail(detail) {
  if (typeof detail === 'string') {
    return detail.trim() ? detail : null;
  }
  if (Array.isArray(detail)) {
    // FastAPI 422: массив объектов валидации вида {msg: string, ...}
    const parts = detail.map((item) => {
      if (item && typeof item === 'object') {
        return typeof item.msg === 'string' ? item.msg : JSON.stringify(item);
      }
      return String(item);
    });
    const joined = parts.join('; ').trim();
    return joined || null;
  }
  if (detail && typeof detail === 'object' && typeof detail.msg === 'string') {
    return detail.msg.trim() ? detail.msg : null;
  }
  return null;
}

function isAbortError(err) {
  return Boolean(err) && err.name === 'AbortError';
}

/**
 * Разбирает тело ответа как JSON только если content-type содержит
 * application/json (иначе там HTML от nginx или пустое тело).
 */
async function parseJsonBody(res) {
  const contentType = res.headers.get('content-type') || '';
  if (!contentType.includes('application/json')) {
    return null;
  }
  try {
    return await res.json();
  } catch (err) {
    if (isAbortError(err)) {
      throw err;
    }
    return null;
  }
}

/**
 * При неуспешном статусе бросает Error с понятным русским сообщением.
 */
async function ensureOk(res) {
  if (res.ok) {
    return;
  }

  const data = await parseJsonBody(res);
  const detail = data ? extractDetail(data.detail) : null;

  let message;
  switch (res.status) {
    case 501:
      message = detail
        ? `Модель генерации не настроена: ${detail}`
        : 'Модель генерации не настроена';
      break;
    case 502:
    case 504:
      message = detail
        ? `Сервис временно недоступен: ${detail}`
        : 'Сервис временно недоступен';
      break;
    case 500:
      message = 'Внутренняя ошибка сервера';
      break;
    default:
      message = detail || `Сервер вернул ошибку ${res.status}`;
      break;
  }

  throw new Error(message);
}

/**
 * Отправляет вопрос в backend и возвращает ответ вида
 * { answer: string, sources: [{ path, header, score }] }.
 * Бросает Error с сообщением на русском при ошибке сервера или сети;
 * AbortError пробрасывается как есть (обрабатывает вызывающий код).
 */
export async function askQuestion(query, { signal } = {}) {
  let res;
  try {
    res = await fetch(ASK_ENDPOINT, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query }),
      signal,
    });
  } catch (err) {
    if (isAbortError(err)) {
      throw err;
    }
    throw new Error('Нет соединения с сервером');
  }

  await ensureOk(res);

  try {
    return await res.json();
  } catch (err) {
    if (isAbortError(err)) {
      throw err;
    }
    throw new Error('Не удалось обработать ответ сервера');
  }
}
