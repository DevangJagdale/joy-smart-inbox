FROM node:20-slim

WORKDIR /app

COPY package.json ./
RUN npm install

COPY . .

EXPOSE 5173

# Dev server is fine for a demo. For production you'd `npm run build` and serve
# the static bundle behind nginx.
CMD ["npm", "run", "dev", "--", "--host", "0.0.0.0"]
